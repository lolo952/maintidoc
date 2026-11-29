"""Encodeurs d'embeddings textuels (BGE-M3) et visuels multilingues compatibles CLIP."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer


def _embedding_dim(model: SentenceTransformer) -> int:
    fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(fn())


class TextEmbedder:
    """Encodeur d'embeddings textuels multilingues (par défaut BAAI/bge-m3)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
        self.dimension = _embedding_dim(self.model)

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode une liste de textes en vecteurs L2-normalisés."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


class MultilingualCLIPEmbedder:
    """Encodeur texte-image multilingue compatible CLIP (Sentence-Transformers ou OpenCLIP)."""

    def __init__(
        self,
        backend: str = "st_multilingual_clip",
        text_model_name: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1",
        image_model_name: str = "sentence-transformers/clip-ViT-B-32",
        device: str = "cpu",
    ) -> None:
        self.backend = backend
        self.text_model_name = text_model_name
        self.image_model_name = image_model_name
        self.device = device

        if backend == "st_multilingual_clip":
            self.text_model = SentenceTransformer(text_model_name, device=device)
            self.image_model = SentenceTransformer(image_model_name, device=device)
            self.dimension = _embedding_dim(self.text_model)
        elif backend in ("openclip_xlmr_b32", "openclip_laion2b_b32"):
            import open_clip
            import torch

            self._torch = torch
            if backend == "openclip_xlmr_b32":
                model_arch, pretrained_tag = "xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k"
            else:
                model_arch, pretrained_tag = "ViT-B-32", "laion2b_s34b_b79k"

            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_arch,
                pretrained=pretrained_tag,
                device=device,
            )
            self.clip_model.eval()
            self.tokenizer = open_clip.get_tokenizer(model_arch)
            self.dimension = 512
        else:
            raise ValueError(f"Backend CLIP non supporté : '{backend}'.")

    def encode_text(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode des requêtes textuelles (français/anglais) dans l'espace CLIP."""
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if self.backend == "st_multilingual_clip":
            vecs = self.text_model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        with self._torch.no_grad():
            tokens = self.tokenizer(list(texts)).to(self.device)
            feats = self.clip_model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.cpu().numpy().astype(np.float32)

    def encode_images(self, image_paths: Sequence[Path | str | Image.Image], batch_size: int = 16) -> np.ndarray:
        """Encode des images/figures/photos dans l'espace CLIP."""
        if not image_paths:
            return np.zeros((0, self.dimension), dtype=np.float32)

        pil_images = [
            img.convert("RGB") if isinstance(img, Image.Image) else Image.open(img).convert("RGB")
            for img in image_paths
        ]

        if self.backend == "st_multilingual_clip":
            vecs = self.image_model.encode(
                pil_images,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vecs, dtype=np.float32)

        all_feats = []
        with self._torch.no_grad():
            for i in range(0, len(pil_images), batch_size):
                batch_imgs = pil_images[i : i + batch_size]
                tensors = self._torch.stack([self.preprocess(im) for im in batch_imgs]).to(self.device)
                feats = self.clip_model.encode_image(tensors)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                all_feats.append(feats.cpu().numpy().astype(np.float32))
        return np.vstack(all_feats)
