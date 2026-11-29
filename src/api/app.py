"""Point d'entrée FastAPI : recherche multimodale et consultation protégée des pages/images."""

from __future__ import annotations

import io
import json
from dataclasses import asdict
from functools import lru_cache
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from src.acces.controle_acces import load_users
from src.config import get_settings
from src.recherche.search import MultimodalRetriever

app = FastAPI(
    title="MaintiDoc API — Livrable 2 (RAG Multimodal)",
    version="0.2.0",
    description="Recherche multimodale texte/image avec contrôle d'accès préalable dans Qdrant.",
)


@lru_cache(maxsize=1)
def get_retriever() -> MultimodalRetriever:
    """Singleton du moteur de recherche pour réutiliser les modèles en mémoire."""
    return MultimodalRetriever(settings=get_settings(), lazy_visual=False)


class SearchHitSchema(BaseModel):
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
    canaux: list[str]


class SearchResponseSchema(BaseModel):
    question: str
    user_id: str
    user_groupes: list[str]
    mode: str
    has_photo: bool
    elapsed_ms: float
    results: list[SearchHitSchema]


class SearchJSONRequest(BaseModel):
    question: str
    user_id: str
    mode: str = "multimodal"
    top_k: int = 5


@app.get("/health")
def health() -> dict[str, str]:
    """Vérifie la disponibilité de l'API."""
    return {"status": "ok", "version": "0.2.0"}


@app.get("/users")
def list_users() -> dict[str, dict]:
    """Liste les profils utilisateurs fictifs configurés."""
    users = load_users(get_settings().users_config_path)
    return {uid: asdict(u) for uid, u in users.items()}


@app.post("/search", response_model=SearchResponseSchema)
async def search_multipart(
    question: str = Form(""),
    user_id: str = Form(...),
    mode: str = Form("multimodal"),
    top_k: int = Form(5),
    photo: Optional[UploadFile] = File(None),
) -> SearchResponseSchema:
    """Recherche multimodale (formulaire multipart : question + utilisateur + photo optionnelle)."""
    photo_bytes = await photo.read() if photo is not None else None
    try:
        resp = get_retriever().search(
            question=question,
            user_id=user_id,
            photo=photo_bytes,
            mode=mode,
            top_k=top_k,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SearchResponseSchema(
        question=resp.question,
        user_id=resp.user_id,
        user_groupes=resp.user_groupes,
        mode=resp.mode,
        has_photo=resp.has_photo,
        elapsed_ms=resp.elapsed_ms,
        results=[SearchHitSchema(**asdict(h)) for h in resp.results],
    )


@app.post("/search/json", response_model=SearchResponseSchema)
def search_json(payload: SearchJSONRequest) -> SearchResponseSchema:
    """Variante JSON pure de /search (sans photo) pour intégration programmatique."""
    try:
        resp = get_retriever().search(
            question=payload.question,
            user_id=payload.user_id,
            photo=None,
            mode=payload.mode,
            top_k=payload.top_k,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return SearchResponseSchema(
        question=resp.question,
        user_id=resp.user_id,
        user_groupes=resp.user_groupes,
        mode=resp.mode,
        has_photo=resp.has_photo,
        elapsed_ms=resp.elapsed_ms,
        results=[SearchHitSchema(**asdict(h)) for h in resp.results],
    )


@app.get("/documents/{document_id}/page/{page}")
def get_document_page(
    document_id: str,
    page: int,
    user_id: str = Query(...),
) -> Response:
    """Ouvre la page d'un document uniquement si l'utilisateur y est autorisé (sinon 403)."""
    try:
        img = get_retriever().get_authorized_page_image(
            user_id=user_id,
            document_id=document_id,
            page=page,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/elements/{element_id}/image")
def get_element_image(
    element_id: str,
    user_id: str = Query(...),
) -> Response:
    """Ouvre l'image d'une figure/photo uniquement si l'utilisateur y est autorisé (sinon 403)."""
    try:
        img = get_retriever().get_authorized_element_image(
            user_id=user_id,
            element_id=element_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")
