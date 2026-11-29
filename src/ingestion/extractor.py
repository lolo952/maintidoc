"""Extraction multimodale (texte, tableaux, OCR, figures/schémas) depuis le corpus MaintiDoc."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from src.acces.controle_acces import parse_groups
from src.config import Settings, get_settings
from src.ingestion.ocr import render_pdf_page_to_pil, run_ocr_on_image

logger = logging.getLogger(__name__)


@dataclass
class ExtractedElement:
    """Élément recherchable (texte, tableau, ocr_texte, figure, schema, photo)."""

    element_id: str
    document_id: str
    titre: str
    version: str
    page: int
    type_element: str  # texte | tableau | ocr_texte | figure | schema | photo | page_scannee
    equipement_id: str
    famille: str
    groupe_acces: list[str]
    fichier_source: str
    texte: str = ""
    image_path: str = ""
    ocr_engine: str = ""
    metadata_extra: dict[str, Any] | None = None

    def to_payload(self) -> dict[str, Any]:
        """Convertit l'élément en charge utile JSON sérialisable pour Qdrant."""
        data = asdict(self)
        if data["metadata_extra"] is None:
            data["metadata_extra"] = {}
        return data


def resolve_corpus_file(corpus_dir: Path, rel_path: str) -> Path:
    """Résout le chemin d'un fichier du corpus avec tolérance sur casse/typo connue."""
    candidate = corpus_dir / rel_path
    if candidate.exists():
        return candidate

    # Tolérance de repli si inventaire.csv n'a pas pu être réécrit (ex. verrou Excel)
    normalized = rel_path.replace("documents/famille1/", "documents/famille_1/")
    normalized = normalized.replace("photo_plaque_pompe_ebera.", "photo_plaque_pompe_ebara.")
    fallback = corpus_dir / normalized
    if fallback.exists():
        logger.warning("Chemin inventaire corrigé à la volée : %s -> %s", rel_path, normalized)
        return fallback

    # Recherche insensible à la casse dans le même dossier parent
    parent = (corpus_dir / normalized).parent
    name_lower = Path(normalized).name.lower()
    if parent.exists():
        for child in parent.iterdir():
            if child.name.lower() == name_lower:
                return child

    raise FileNotFoundError(f"Fichier introuvable dans le corpus : {candidate}")


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text_structured(
    text: str,
    target_chars: int = 1400,
    overlap_chars: int = 200,
    min_chars: int = 40,
) -> list[str]:
    """Découpe un texte selon sa structure (paragraphes/sections) avec chevauchement contrôlé.

    1400 caractères ≈ 320-380 tokens en français/anglais ; chevauchement 200 caractères ≈ 50 tokens.
    """
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= target_chars:
        return [cleaned] if len(cleaned) >= min_chars else [cleaned]

    # Découpage prioritaire aux limites de paragraphes / sections
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # Si un seul paragraphe dépasse target_chars, on le découpe par phrases/lignes
        if len(para) > target_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?;\n])\s+", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= target_chars:
                    buf = f"{buf} {sent}".strip() if buf else sent
                else:
                    if buf:
                        chunks.append(buf.strip())
                        tail = buf[-overlap_chars:] if overlap_chars > 0 else ""
                        buf = f"{tail} {sent}".strip() if tail else sent
                    else:
                        # Coupe dure si une phrase unique est très longue
                        for start in range(0, len(sent), target_chars - overlap_chars):
                            chunks.append(sent[start : start + target_chars].strip())
                        buf = ""
            if buf:
                chunks.append(buf.strip())
            continue

        if len(current) + len(para) + 2 <= target_chars:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current.strip())
                tail = current[-overlap_chars:] if overlap_chars > 0 else ""
                # Évite de couper un mot au début du chevauchement
                if tail and " " in tail:
                    tail = tail[tail.find(" ") + 1 :]
                current = f"{tail}\n\n{para}".strip() if tail else para
            else:
                current = para

    if current.strip():
        chunks.append(current.strip())

    return [c for c in chunks if len(c.strip()) >= min_chars] or [cleaned]


def _table_to_markdown(table_data: list[list[Any]]) -> str:
    """Convertit un tableau PyMuPDF en texte Markdown structuré."""
    rows: list[list[str]] = []
    for row in table_data:
        cleaned_row = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
        if any(cleaned_row):
            rows.append(cleaned_row)
    if not rows:
        return ""
    header = rows[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in rows[1:]:
        padded = r + [""] * max(0, len(header) - len(r))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def _find_repeated_xrefs(doc: fitz.Document) -> set[int]:
    """Identifie les images répétées sur > 40% des pages (logos d'en-tête/pied de page)."""
    if len(doc) <= 2:
        return set()
    counts: Counter[int] = Counter()
    for page in doc:
        page_xrefs = {img[0] for img in page.get_images(full=True)}
        for xref in page_xrefs:
            counts[xref] += 1
    threshold = max(3, int(len(doc) * 0.45))
    return {xref for xref, cnt in counts.items() if cnt >= threshold}


def _extract_caption_context(page_text: str, fig_idx: int) -> str:
    """Récupère les légendes Fig./Tab./Schéma sur la page pour enrichir les métadonnées visuelles."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    captions = [
        ln
        for ln in lines
        if re.match(r"^(fig\.?|figure|sch[eé]ma|tab\.?|tableau|illustration)\b", ln, re.IGNORECASE)
    ]
    if captions and fig_idx < len(captions):
        return captions[fig_idx]
    if captions:
        return " ; ".join(captions[:3])
    return " ".join(lines[:4])[:300]


def load_inventory(inventaire_path: Path) -> list[dict[str, str]]:
    """Charge toutes les lignes de inventaire.csv."""
    with open(inventaire_path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def extract_document_elements(
    row: dict[str, str],
    corpus_dir: Path,
    extracted_images_dir: Path,
    ocr_engine: str = "rapidocr",
    chunk_size_chars: int = 1400,
    chunk_overlap_chars: int = 200,
) -> tuple[list[ExtractedElement], list[ExtractedElement]]:
    """Extrait les éléments textuels et visuels d'une entrée de inventaire.csv."""
    doc_id = row["document_id"]
    titre = row["titre"]
    version = row["version"]
    equipement_id = row["equipement_id"]
    famille = row["famille_equipement"]
    fmt = row["format"].strip().lower()
    doc_type = row["type_document"].strip().lower()
    groups = parse_groups(row["groupe_acces"])
    fichier_rel = row["fichier"]
    source_path = resolve_corpus_file(corpus_dir, fichier_rel)

    text_elements: list[ExtractedElement] = []
    visual_elements: list[ExtractedElement] = []
    extracted_images_dir.mkdir(parents=True, exist_ok=True)

    # Cas 1 : Photographie autonome (format = image)
    if fmt == "image":
        pil_img = Image.open(source_path).convert("RGB")
        out_img = extracted_images_dir / f"{doc_id}_p1_img0.png"
        pil_img.save(out_img, format="PNG")
        desc = f"{titre}. Équipement : {equipement_id}. Détails visuels : {row.get('elements_visuels', '')}."
        ocr_res = run_ocr_on_image(pil_img, engine=ocr_engine)
        full_desc = desc if not ocr_res.text.strip() else f"{desc}\nTexte visible (OCR) : {ocr_res.text.strip()}"

        visual_elements.append(
            ExtractedElement(
                element_id=f"{doc_id}_p1_img0",
                document_id=doc_id,
                titre=titre,
                version=version,
                page=1,
                type_element="photo",
                equipement_id=equipement_id,
                famille=famille,
                groupe_acces=groups,
                fichier_source=fichier_rel,
                texte=full_desc,
                image_path=str(out_img),
                ocr_engine=ocr_engine if ocr_res.text.strip() else "",
            )
        )
        # Ajoute également une fiche descriptive dans l'index textuel pour faciliter le rappel hybride
        text_elements.append(
            ExtractedElement(
                element_id=f"{doc_id}_p1_desc0",
                document_id=doc_id,
                titre=titre,
                version=version,
                page=1,
                type_element="photo",
                equipement_id=equipement_id,
                famille=famille,
                groupe_acces=groups,
                fichier_source=fichier_rel,
                texte=full_desc,
                image_path=str(out_img),
                ocr_engine=ocr_engine if ocr_res.text.strip() else "",
            )
        )
        return text_elements, visual_elements

    # Cas 2 & 3 : PDF scanné ou PDF texte
    pdf_doc = fitz.open(str(source_path))
    try:
        repeated_xrefs = _find_repeated_xrefs(pdf_doc)
        seen_hashes: set[str] = set()

        for page_idx in range(len(pdf_doc)):
            page_num = page_idx + 1
            page = pdf_doc[page_idx]
            raw_text = _clean_text(page.get_text("text"))

            # PDF scanné ou page quasiment sans texte natif -> OCR local obligatoire
            if fmt == "pdf_scanne" or len(raw_text) < 40:
                page_img = render_pdf_page_to_pil(source_path, page_idx, dpi=200)
                page_img_path = extracted_images_dir / f"{doc_id}_p{page_num}_page.png"
                page_img.save(page_img_path, format="PNG")

                ocr_res = run_ocr_on_image(page_img, engine=ocr_engine)
                ocr_text = _clean_text(ocr_res.text)
                if ocr_text:
                    for c_idx, chunk in enumerate(
                        chunk_text_structured(ocr_text, chunk_size_chars, chunk_overlap_chars)
                    ):
                        text_elements.append(
                            ExtractedElement(
                                element_id=f"{doc_id}_p{page_num}_ocr{c_idx}",
                                document_id=doc_id,
                                titre=titre,
                                version=version,
                                page=page_num,
                                type_element="ocr_texte",
                                equipement_id=equipement_id,
                                famille=famille,
                                groupe_acces=groups,
                                fichier_source=fichier_rel,
                                texte=chunk,
                                image_path=str(page_img_path),
                                ocr_engine=ocr_engine,
                                metadata_extra={"ocr_confidence": round(ocr_res.mean_confidence, 4)},
                            )
                        )
                visual_elements.append(
                    ExtractedElement(
                        element_id=f"{doc_id}_p{page_num}_page",
                        document_id=doc_id,
                        titre=titre,
                        version=version,
                        page=page_num,
                        type_element="page_scannee",
                        equipement_id=equipement_id,
                        famille=famille,
                        groupe_acces=groups,
                        fichier_source=fichier_rel,
                        texte=f"{titre} (page {page_num} scannée). {ocr_text[:400]}",
                        image_path=str(page_img_path),
                        ocr_engine=ocr_engine,
                    )
                )
                continue

            # Extraction des tableaux (PyMuPDF find_tables)
            table_bboxes: list[fitz.Rect] = []
            try:
                finder = page.find_tables()
                tables = finder.tables if finder else []
            except Exception:
                tables = []

            for t_idx, tab in enumerate(tables):
                try:
                    data = tab.extract()
                except Exception:
                    continue
                md_table = _table_to_markdown(data)
                if len(md_table) < 30:
                    continue
                table_bboxes.append(fitz.Rect(tab.bbox))
                for c_idx, chunk in enumerate(
                    chunk_text_structured(md_table, max(chunk_size_chars, 1800), chunk_overlap_chars)
                ):
                    text_elements.append(
                        ExtractedElement(
                            element_id=f"{doc_id}_p{page_num}_tab{t_idx}_{c_idx}",
                            document_id=doc_id,
                            titre=titre,
                            version=version,
                            page=page_num,
                            type_element="tableau",
                            equipement_id=equipement_id,
                            famille=famille,
                            groupe_acces=groups,
                            fichier_source=fichier_rel,
                            texte=chunk,
                        )
                    )

            # Extraction du texte par blocs en évitant la duplication avec les tableaux
            blocks = page.get_text("blocks")
            blocks_sorted = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
            non_table_blocks: list[str] = []
            for blk in blocks_sorted:
                if blk[6] != 0:  # ignorer les blocs image
                    continue
                blk_rect = fitz.Rect(blk[:4])
                if any(blk_rect.intersects(tb) and blk_rect.intersect(tb).get_area() > 0.6 * max(1.0, blk_rect.get_area()) for tb in table_bboxes):
                    continue
                txt = _clean_text(blk[4])
                if txt:
                    non_table_blocks.append(txt)

            page_narrative = "\n\n".join(non_table_blocks) if non_table_blocks else raw_text
            for c_idx, chunk in enumerate(
                chunk_text_structured(page_narrative, chunk_size_chars, chunk_overlap_chars)
            ):
                text_elements.append(
                    ExtractedElement(
                        element_id=f"{doc_id}_p{page_num}_txt{c_idx}",
                        document_id=doc_id,
                        titre=titre,
                        version=version,
                        page=page_num,
                        type_element="texte",
                        equipement_id=equipement_id,
                        famille=famille,
                        groupe_acces=groups,
                        fichier_source=fichier_rel,
                        texte=chunk,
                    )
                )

            # Extraction des images/figures raster embarquées
            fig_count_on_page = 0
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in repeated_xrefs:
                    continue
                try:
                    base_img = pdf_doc.extract_image(xref)
                    img_bytes = base_img["image"]
                    pil_fig = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                except Exception:
                    continue

                w, h = pil_fig.size
                if w < 110 or h < 110 or max(w / max(1, h), h / max(1, w)) > 7.0:
                    continue

                # Ignorer les aplats uniformes / petits logos décoratifs (< 5 Ko)
                import numpy as np

                if float(np.asarray(pil_fig).std()) < 10.0:
                    continue

                img_hash = hashlib.sha1(img_bytes).hexdigest()[:16]
                if img_hash in seen_hashes:
                    continue

                out_fig = extracted_images_dir / f"{doc_id}_p{page_num}_fig{fig_count_on_page}.png"
                pil_fig.save(out_fig, format="PNG")
                if out_fig.stat().st_size < 5000:
                    out_fig.unlink(missing_ok=True)
                    continue
                seen_hashes.add(img_hash)
                caption = _extract_caption_context(raw_text, fig_count_on_page)
                visual_elements.append(
                    ExtractedElement(
                        element_id=f"{doc_id}_p{page_num}_fig{fig_count_on_page}",
                        document_id=doc_id,
                        titre=titre,
                        version=version,
                        page=page_num,
                        type_element="schema" if doc_type == "schema" else "figure",
                        equipement_id=equipement_id,
                        famille=famille,
                        groupe_acces=groups,
                        fichier_source=fichier_rel,
                        texte=f"{titre} (p.{page_num}) — {caption}",
                        image_path=str(out_fig),
                    )
                )
                fig_count_on_page += 1

            # Repli schémas vectoriels (si page contient dessins vectoriels ou schémas sans image raster extraite)
            has_vector_schema = len(page.get_drawings()) >= 20 or doc_type == "schema"
            mentions_figure = bool(re.search(r"\b(fig\.?|figure|sch[eé]ma)\b", raw_text, re.IGNORECASE))
            if fig_count_on_page == 0 and (has_vector_schema or mentions_figure):
                rendered = render_pdf_page_to_pil(source_path, page_idx, dpi=150)
                out_schema = extracted_images_dir / f"{doc_id}_p{page_num}_schema.png"
                rendered.save(out_schema, format="PNG")
                caption = _extract_caption_context(raw_text, 0)
                visual_elements.append(
                    ExtractedElement(
                        element_id=f"{doc_id}_p{page_num}_schema",
                        document_id=doc_id,
                        titre=titre,
                        version=version,
                        page=page_num,
                        type_element="schema" if doc_type == "schema" else "figure",
                        equipement_id=equipement_id,
                        famille=famille,
                        groupe_acces=groups,
                        fichier_source=fichier_rel,
                        texte=f"{titre} (p.{page_num}) — {caption}",
                        image_path=str(out_schema),
                    )
                )
    finally:
        pdf_doc.close()

    return text_elements, visual_elements


def ingest_corpus(
    corpus_dir: Path | str | None = None,
    settings: Settings | None = None,
    max_docs: int | None = None,
    ocr_engine: str | None = None,
    save_manifest: bool = True,
) -> tuple[list[ExtractedElement], list[ExtractedElement]]:
    """Exécute l'extraction complète du corpus depuis inventaire.csv."""
    cfg = settings or get_settings()
    c_dir = Path(corpus_dir) if corpus_dir else cfg.corpus_dir
    inv_path = c_dir / "inventaire.csv" if (c_dir / "inventaire.csv").exists() else cfg.inventaire_path
    rows = load_inventory(inv_path)
    if max_docs is not None:
        rows = rows[:max_docs]

    engine = ocr_engine or cfg.ocr_engine
    all_text: list[ExtractedElement] = []
    all_visual: list[ExtractedElement] = []

    for row in rows:
        t_els, v_els = extract_document_elements(
            row=row,
            corpus_dir=c_dir,
            extracted_images_dir=cfg.extracted_images_dir,
            ocr_engine=engine,
        )
        all_text.extend(t_els)
        all_visual.extend(v_els)

    if save_manifest:
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = cfg.data_dir / "elements_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "text_count": len(all_text),
                    "visual_count": len(all_visual),
                    "text_elements": [e.to_payload() for e in all_text],
                    "visual_elements": [e.to_payload() for e in all_visual],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    return all_text, all_visual
