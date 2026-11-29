"""Script unique d'ingestion et d'indexation du corpus MaintiDoc dans Qdrant.

Usage :
    python scripts/ingest.py --corpus corpus/
    python scripts/ingest.py --corpus corpus/ --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings
from src.indexation.embedders import MultilingualCLIPEmbedder, TextEmbedder
from src.indexation.qdrant_store import QdrantStore
from src.ingestion.extractor import ingest_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion et indexation multimodale MaintiDoc.")
    parser.add_argument("--corpus", default="corpus/", help="Chemin vers le dossier du corpus.")
    parser.add_argument("--ocr", default=None, help="Moteur OCR local (rapidocr ou easyocr).")
    parser.add_argument("--limit", type=int, default=None, help="Limiter aux N premiers documents (test).")
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Extrait uniquement les éléments sans les pousser dans Qdrant.",
    )
    args = parser.parse_args()

    settings = get_settings()
    t_start = time.perf_counter()

    print(f"[1/4] Extraction & OCR du corpus ({args.corpus})...")
    t_ext = time.perf_counter()
    text_elements, visual_elements = ingest_corpus(
        corpus_dir=args.corpus,
        settings=settings,
        max_docs=args.limit,
        ocr_engine=args.ocr or settings.ocr_engine,
        save_manifest=True,
    )
    ext_duration = time.perf_counter() - t_ext
    print(
        f"      -> {len(text_elements)} éléments textuels, "
        f"{len(visual_elements)} éléments visuels extraits en {ext_duration:.2f} s."
    )

    if args.skip_index:
        return

    store = QdrantStore(settings)

    print(f"[2/4] Encodage textuel ({settings.text_embedding_model})...")
    t_txt = time.perf_counter()
    text_embedder = TextEmbedder(model_name=settings.text_embedding_model)
    text_vecs = text_embedder.encode([el.texte for el in text_elements], batch_size=16)
    txt_duration = time.perf_counter() - t_txt
    print(f"      -> {len(text_vecs)} vecteurs ({text_embedder.dimension}d) en {txt_duration:.2f} s.")

    print(f"[3/4] Encodage visuel ({settings.visual_image_model})...")
    t_vis = time.perf_counter()
    visual_embedder = MultilingualCLIPEmbedder(
        backend="st_multilingual_clip",
        text_model_name=settings.visual_text_model,
        image_model_name=settings.visual_image_model,
    )
    visual_vecs = visual_embedder.encode_images([el.image_path for el in visual_elements], batch_size=16)
    vis_duration = time.perf_counter() - t_vis
    print(f"      -> {len(visual_vecs)} vecteurs ({visual_embedder.dimension}d) en {vis_duration:.2f} s.")

    print("[4/4] Indexation dans Qdrant...")
    t_qd = time.perf_counter()
    store.recreate_collection(settings.qdrant_text_collection, text_embedder.dimension)
    n_txt = store.upsert_elements(settings.qdrant_text_collection, text_elements, text_vecs)

    store.recreate_collection(settings.qdrant_visual_collection, visual_embedder.dimension)
    n_vis = store.upsert_elements(settings.qdrant_visual_collection, visual_elements, visual_vecs)
    qd_duration = time.perf_counter() - t_qd
    total_duration = time.perf_counter() - t_start

    stats = {
        "corpus": str(args.corpus),
        "limit": args.limit,
        "ocr_engine": args.ocr or settings.ocr_engine,
        "text_model": settings.text_embedding_model,
        "visual_text_model": settings.visual_text_model,
        "visual_image_model": settings.visual_image_model,
        "text_elements_indexed": n_txt,
        "visual_elements_indexed": n_vis,
        "extraction_s": round(ext_duration, 2),
        "text_encoding_s": round(txt_duration, 2),
        "visual_encoding_s": round(vis_duration, 2),
        "qdrant_upsert_s": round(qd_duration, 2),
        "total_s": round(total_duration, 2),
    }
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with open(settings.data_dir / "ingestion_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"Terminé : {n_txt} points texte + {n_vis} points visuels indexés en {total_duration:.2f} s.")


if __name__ == "__main__":
    main()
