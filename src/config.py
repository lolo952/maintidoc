"""Configuration centralisée du projet MaintiDoc (Livrable 2)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Paramètres d'exécution chargés depuis les variables d'environnement."""

    base_dir: Path = BASE_DIR
    corpus_dir: Path = Path(os.getenv("CORPUS_DIR", str(BASE_DIR / "corpus")))
    inventaire_path: Path = Path(os.getenv("INVENTAIRE_PATH", str(BASE_DIR / "corpus" / "inventaire.csv")))
    data_dir: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    extracted_images_dir: Path = Path(
        os.getenv("EXTRACTED_IMAGES_DIR", str(BASE_DIR / "data" / "extracted_images"))
    )
    users_config_path: Path = Path(
        os.getenv("USERS_CONFIG_PATH", str(BASE_DIR / "config" / "utilisateurs.yaml"))
    )

    qdrant_host: str = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port: int = int(os.getenv("QDRANT_PORT", "6333"))
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_text_collection: str = os.getenv("QDRANT_TEXT_COLLECTION", "maintidoc_texte")
    qdrant_visual_collection: str = os.getenv("QDRANT_VISUAL_COLLECTION", "maintidoc_visuel")

    text_embedding_model: str = os.getenv("TEXT_EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    visual_text_model: str = os.getenv(
        "VISUAL_TEXT_MODEL", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    )
    visual_image_model: str = os.getenv(
        "VISUAL_IMAGE_MODEL", "sentence-transformers/clip-ViT-B-32"
    )
    ocr_engine: str = os.getenv("OCR_ENGINE", "rapidocr")

    chunk_size_tokens: int = int(os.getenv("CHUNK_SIZE_TOKENS", "350"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))
    rrf_k: int = int(os.getenv("RRF_K", "60"))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "5"))

    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    streamlit_port: int = int(os.getenv("STREAMLIT_PORT", "8502"))


def get_settings() -> Settings:
    """Retourne l'instance de configuration courante."""
    return Settings()
