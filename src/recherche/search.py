"""Moteur de recherche multimodale (texte + visuel + photo) avec RRF et filtrage préalable."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from src.acces.controle_acces import (
    UserContext,
    assert_document_access,
    authenticate_user,
    build_qdrant_access_filter,
    load_inventory_index,
)
from src.config import Settings, get_settings
from src.indexation.embedders import MultilingualCLIPEmbedder, TextEmbedder
from src.indexation.qdrant_store import QdrantStore
from src.ingestion.extractor import resolve_corpus_file
from src.ingestion.ocr import render_pdf_page_to_pil


@dataclass
class SearchHit:
    """Résultat individuel retourné par la recherche MaintiDoc."""

    rank: int
    element_id: str
    document_id: str
    titre: str
    version: str
    page: int
    type_element: str
    equipement_id: str
    famille: str
    groupe_acces: list[str]
    extrait: str
    image_path: str
    fichier_source: str
    score: float
    canaux: list[str] = field(default_factory=list)


@dataclass
class SearchResponse:
    """Réponse structurée d'une requête de recherche."""

    question: str
    user_id: str
    user_groupes: list[str]
    mode: str
    has_photo: bool
    elapsed_ms: float
    results: list[SearchHit]


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[Any]],
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[Any, float, list[str]]]:
    """Fusionne plusieurs listes ordonnées par Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    points_by_id: dict[str, Any] = {}
    channels_by_id: dict[str, list[str]] = {}
    w_map = weights or {}

    for channel_name, points in ranked_lists.items():
        w = w_map.get(channel_name, 1.0)
        for rank_idx, pt in enumerate(points, start=1):
            payload = pt.payload or {}
            el_id = str(payload.get("element_id") or pt.id)
            points_by_id.setdefault(el_id, pt)
            scores[el_id] = scores.get(el_id, 0.0) + w * (1.0 / (k + rank_idx))
            channels_by_id.setdefault(el_id, [])
            if channel_name not in channels_by_id[el_id]:
                channels_by_id[el_id].append(channel_name)

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(points_by_id[el_id], sc, channels_by_id[el_id]) for el_id, sc in ordered]


class MultimodalRetriever:
    """Chaîne de recherche texte + CLIP + photo avec contrôle d'accès avant recherche."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: QdrantStore | None = None,
        text_embedder: TextEmbedder | None = None,
        visual_embedder: MultilingualCLIPEmbedder | None = None,
        lazy_visual: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or QdrantStore(self.settings)
        self._text_embedder = text_embedder
        self._visual_embedder = visual_embedder
        self._inventory_index: dict[str, dict] | None = None

        if not lazy_visual and self._visual_embedder is None:
            self._get_visual_embedder()

    def _get_text_embedder(self) -> TextEmbedder:
        if self._text_embedder is None:
            self._text_embedder = TextEmbedder(model_name=self.settings.text_embedding_model)
        return self._text_embedder

    def _get_visual_embedder(self) -> MultilingualCLIPEmbedder:
        if self._visual_embedder is None:
            self._visual_embedder = MultilingualCLIPEmbedder(
                backend="st_multilingual_clip",
                text_model_name=self.settings.visual_text_model,
                image_model_name=self.settings.visual_image_model,
            )
        return self._visual_embedder

    def _get_inventory(self) -> dict[str, dict]:
        if self._inventory_index is None:
            self._inventory_index = load_inventory_index(self.settings.inventaire_path)
        return self._inventory_index

    def _load_photo(self, photo: Image.Image | Path | str | bytes) -> Image.Image:
        if isinstance(photo, Image.Image):
            return photo.convert("RGB")
        if isinstance(photo, (bytes, bytearray)):
            return Image.open(io.BytesIO(photo)).convert("RGB")
        return Image.open(photo).convert("RGB")

    def search(
        self,
        question: str,
        user_id: str,
        photo: Image.Image | Path | str | bytes | None = None,
        mode: str = "multimodal",
        top_k: int | None = None,
        prefetch_limit: int = 20,
    ) -> SearchResponse:
        """Exécute la recherche filtrée par groupes de l'utilisateur."""
        t0 = time.perf_counter()
        user: UserContext = authenticate_user(user_id, self.settings.users_config_path)
        access_filter = build_qdrant_access_filter(user)
        k_out = top_k or self.settings.default_top_k

        ranked_lists: dict[str, list[Any]] = {}

        # 1. Recherche textuelle (BGE-M3) sur l'index texte filtré par groupe
        if question.strip():
            q_text_vec = self._get_text_embedder().encode([question])[0]
            ranked_lists["texte"] = self.store.query(
                collection_name=self.settings.qdrant_text_collection,
                query_vector=q_text_vec,
                access_filter=access_filter,
                limit=prefetch_limit,
            )

        # 2. Recherche visuelle (CLIP multilingue : question -> figures + photo -> figures)
        if mode == "multimodal":
            vis_embedder = self._get_visual_embedder()
            if question.strip():
                q_vis_text_vec = vis_embedder.encode_text([question])[0]
                ranked_lists["visuel_texte"] = self.store.query(
                    collection_name=self.settings.qdrant_visual_collection,
                    query_vector=q_vis_text_vec,
                    access_filter=access_filter,
                    limit=prefetch_limit,
                )
            if photo is not None:
                pil_photo = self._load_photo(photo)
                q_vis_img_vec = vis_embedder.encode_images([pil_photo])[0]
                ranked_lists["visuel_photo"] = self.store.query(
                    collection_name=self.settings.qdrant_visual_collection,
                    query_vector=q_vis_img_vec,
                    access_filter=access_filter,
                    limit=prefetch_limit,
                )

        if mode == "texte_seul":
            raw_pts = ranked_lists.get("texte", [])[:k_out]
            fused = [(pt, float(pt.score), ["texte"]) for pt in raw_pts]
        else:
            fused = reciprocal_rank_fusion(
                ranked_lists,
                k=self.settings.rrf_k,
                weights={"texte": 1.0, "visuel_texte": 0.9, "visuel_photo": 1.25},
            )[:k_out]

        hits: list[SearchHit] = []
        for idx, (pt, score, channels) in enumerate(fused, start=1):
            p = pt.payload or {}
            txt = str(p.get("texte", "")).strip()
            extrait = txt[:320] + ("..." if len(txt) > 320 else "")
            hits.append(
                SearchHit(
                    rank=idx,
                    element_id=str(p.get("element_id", "")),
                    document_id=str(p.get("document_id", "")),
                    titre=str(p.get("titre", "")),
                    version=str(p.get("version", "")),
                    page=int(p.get("page", 1)),
                    type_element=str(p.get("type_element", "")),
                    equipement_id=str(p.get("equipement_id", "")),
                    famille=str(p.get("famille", "")),
                    groupe_acces=list(p.get("groupe_acces", [])),
                    extrait=extrait,
                    image_path=str(p.get("image_path", "")),
                    fichier_source=str(p.get("fichier_source", "")),
                    score=round(float(score), 6),
                    canaux=channels,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResponse(
            question=question,
            user_id=user.user_id,
            user_groupes=user.groupes,
            mode=mode,
            has_photo=photo is not None,
            elapsed_ms=round(elapsed_ms, 2),
            results=hits,
        )

    def get_authorized_page_image(
        self,
        user_id: str,
        document_id: str,
        page: int = 1,
        dpi: int = 150,
    ) -> Image.Image:
        """Retourne l'image d'une page uniquement si l'utilisateur y a accès."""
        user = authenticate_user(user_id, self.settings.users_config_path)
        doc_meta = assert_document_access(user, document_id, self._get_inventory())
        src_path = resolve_corpus_file(self.settings.corpus_dir, doc_meta["fichier"])

        if doc_meta["format"].strip().lower() == "image":
            return Image.open(src_path).convert("RGB")

        page_idx = max(0, int(page) - 1)
        return render_pdf_page_to_pil(src_path, page_idx, dpi=dpi)

    def get_authorized_element_image(self, user_id: str, element_id: str) -> Image.Image:
        """Retourne l'image d'un élément extrait uniquement si l'utilisateur y a accès."""
        user = authenticate_user(user_id, self.settings.users_config_path)
        # Retrouve le document_id préfixe de element_id (<doc_id>_p<N>_...)
        inv = self._get_inventory()
        matched_doc_id = None
        for doc_id in sorted(inv.keys(), key=len, reverse=True):
            if element_id.startswith(doc_id + "_"):
                matched_doc_id = doc_id
                break
        if matched_doc_id is None:
            raise FileNotFoundError(f"Élément introuvable : '{element_id}'.")

        assert_document_access(user, matched_doc_id, inv)
        img_path = self.settings.extracted_images_dir / f"{element_id}.png"
        if not img_path.exists():
            raise FileNotFoundError(f"Image extraite absente : '{img_path}'.")
        return Image.open(img_path).convert("RGB")
