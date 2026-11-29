"""Gestion des collections Qdrant (indexation texte et visuel + index payload)."""

from __future__ import annotations

import uuid
from typing import Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from src.config import Settings, get_settings
from src.ingestion.extractor import ExtractedElement


def deterministic_point_id(element_id: str) -> str:
    """Génère un UUID déterministe à partir de element_id pour des upserts idempotents."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, element_id))


class QdrantStore:
    """Encapsule les deux collections Qdrant (texte et visuel) et leurs index de métadonnées."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = QdrantClient(url=self.settings.qdrant_url, timeout=60.0)

    def recreate_collection(self, collection_name: str, vector_size: int) -> None:
        """Crée (ou recrée) une collection Qdrant avec index sur les champs de filtrage."""
        if self.client.collection_exists(collection_name):
            self.client.delete_collection(collection_name)

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

        # Création des index de charge utile avant l'insertion pour filtrage rapide
        for field_name, schema_type in [
            ("groupe_acces", models.PayloadSchemaType.KEYWORD),
            ("document_id", models.PayloadSchemaType.KEYWORD),
            ("famille", models.PayloadSchemaType.KEYWORD),
            ("type_element", models.PayloadSchemaType.KEYWORD),
            ("equipement_id", models.PayloadSchemaType.KEYWORD),
            ("page", models.PayloadSchemaType.INTEGER),
        ]:
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=schema_type,
            )

    def upsert_elements(
        self,
        collection_name: str,
        elements: Sequence[ExtractedElement],
        vectors: np.ndarray,
        batch_size: int = 128,
    ) -> int:
        """Insère les vecteurs et leurs métadonnées en charge utile dans Qdrant."""
        if len(elements) != len(vectors):
            raise ValueError("Nombre d'éléments et de vecteurs incompatible.")
        if not elements:
            return 0

        points = [
            models.PointStruct(
                id=deterministic_point_id(el.element_id),
                vector=vectors[idx].tolist(),
                payload=el.to_payload(),
            )
            for idx, el in enumerate(elements)
        ]

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )
        return len(points)

    def query(
        self,
        collection_name: str,
        query_vector: np.ndarray,
        access_filter: models.Filter,
        limit: int = 20,
    ) -> list[models.ScoredPoint]:
        """Exécute une recherche filtrée AVANT parcours vectoriel dans Qdrant."""
        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector.tolist(),
            query_filter=access_filter,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)
