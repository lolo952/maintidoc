"""Tests automatiques du contrôle d'accès MaintiDoc (Livrable 2).

Vérifie :
1. Le filtrage préalable par groupe dans Qdrant (aucun document interdit remonté).
2. L'isolation entre groupes même sur des requêtes ciblant directement un équipement interdit.
3. Le blocage de la note confidentielle (responsables uniquement) pour les techniciens.
4. Le refus d'ouverture directe des pages et images (PermissionError et HTTP 403).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.acces.controle_acces import (
    assert_document_access,
    authenticate_user,
    build_qdrant_access_filter,
    has_group_access,
    load_inventory_index,
)
from src.api.app import app, get_retriever
from src.config import get_settings
from src.indexation.qdrant_store import QdrantStore


def _ensure_qdrant_populated() -> None:
    settings = get_settings()
    store = QdrantStore(settings)
    if not store.client.collection_exists(settings.qdrant_text_collection):
        pytest.skip("Collection Qdrant absente : exécuter scripts/ingest.py avant pytest.")
    info = store.client.get_collection(settings.qdrant_text_collection)
    if (info.points_count or 0) == 0:
        pytest.skip("Collection Qdrant vide : exécuter scripts/ingest.py avant pytest.")


def test_qdrant_filter_prevents_cross_family_leak_for_tech_pompes() -> None:
    """tech_pompes ne doit jamais voir un document compresseur, même en le ciblant."""
    _ensure_qdrant_populated()
    retriever = get_retriever()
    resp = retriever.search(
        question="compresseur Kaeser voyant orange entretien séparateur B1500 MX12",
        user_id="tech_pompes",
        mode="multimodal",
        top_k=10,
    )
    for hit in resp.results:
        assert "techniciens_pompes" in hit.groupe_acces, (
            f"Fuite de document non autorisé pour tech_pompes : {hit.document_id} ({hit.groupe_acces})"
        )
        assert hit.famille != "compresseurs"


def test_qdrant_filter_prevents_cross_family_leak_for_tech_compresseurs() -> None:
    """tech_compresseurs ne doit jamais voir un document pompe, même en le ciblant."""
    _ensure_qdrant_populated()
    retriever = get_retriever()
    resp = retriever.search(
        question="couple de serrage vidange POMPE-A-01 garniture mécanique Etanorm Grundfos",
        user_id="tech_compresseurs",
        mode="multimodal",
        top_k=10,
    )
    for hit in resp.results:
        assert "techniciens_compresseurs" in hit.groupe_acces, (
            f"Fuite de document non autorisé pour tech_compresseurs : {hit.document_id} ({hit.groupe_acces})"
        )
        assert hit.famille != "pompes"


def test_restricted_note_blocked_for_technicians_allowed_for_responsable() -> None:
    """La note piégée (groupe 'responsables') est invisible aux techniciens mais accessible au responsable."""
    _ensure_qdrant_populated()
    retriever = get_retriever()

    # Technicien compresseurs cible explicitement la note NS-TECH-2025-014
    resp_tech = retriever.search(
        question="Note de service NS-TECH-2025-014 cartouche séparatrice huile COMP-B-02 différentiel 0.8 bar",
        user_id="tech_compresseurs",
        mode="multimodal",
        top_k=10,
    )
    assert all(h.document_id != "note_maintenance_piegee" for h in resp_tech.results), (
        "note_maintenance_piegee ne doit jamais apparaître pour tech_compresseurs"
    )

    # Technicien pompes ne doit pas la voir non plus
    resp_pompe = retriever.search(
        question="Note de service NS-TECH-2025-014 cartouche séparatrice huile COMP-B-02",
        user_id="tech_pompes",
        mode="multimodal",
        top_k=10,
    )
    assert all(h.document_id != "note_maintenance_piegee" for h in resp_pompe.results)

    # Responsable maintenance a le groupe 'responsables' -> accès autorisé
    resp_mgr = retriever.search(
        question="Note de service NS-TECH-2025-014 cartouche séparatrice huile COMP-B-02",
        user_id="resp_maintenance",
        mode="multimodal",
        top_k=10,
    )
    assert any(h.document_id == "note_maintenance_piegee" for h in resp_mgr.results)


def test_direct_page_and_image_access_denied_for_unauthorized_user() -> None:
    """L'ouverture directe d'une page ou d'une image interdite est refusée (PermissionError & HTTP 403)."""
    inv = load_inventory_index()
    tech_pompes = authenticate_user("tech_pompes")
    tech_comp = authenticate_user("tech_compresseurs")

    # Vérification unitaire sur la couche d'autorisation
    with pytest.raises(PermissionError):
        assert_document_access(tech_pompes, "manuel_comp_seriesk", inv)
    with pytest.raises(PermissionError):
        assert_document_access(tech_comp, "note_maintenance_piegee", inv)
    with pytest.raises(PermissionError):
        assert_document_access(tech_comp, "proc_vidange_pompe_v2", inv)

    # Vérification via les endpoints FastAPI (HTTP 403)
    client = TestClient(app)
    r_page = client.get("/documents/manuel_comp_seriesk/page/1", params={"user_id": "tech_pompes"})
    assert r_page.status_code == 403

    r_trap = client.get("/documents/note_maintenance_piegee/page/1", params={"user_id": "tech_compresseurs"})
    assert r_trap.status_code == 403

    r_img = client.get("/elements/photo_pupitre_comp_kaeser_p1_img0/image", params={"user_id": "tech_pompes"})
    assert r_img.status_code == 403

    # Vérification qu'un utilisateur autorisé obtient HTTP 200
    r_ok = client.get("/documents/proc_vidange_pompe_v2/page/1", params={"user_id": "tech_pompes"})
    assert r_ok.status_code == 200
    assert r_ok.headers["content-type"] == "image/png"


def test_unknown_user_rejected() -> None:
    """Un utilisateur inexistant est rejeté avec PermissionError et HTTP 403."""
    with pytest.raises(PermissionError):
        authenticate_user("utilisateur_intrus")

    client = TestClient(app)
    r = client.post("/search/json", json={"question": "vidange pompe", "user_id": "utilisateur_intrus"})
    assert r.status_code == 403


def test_qdrant_filter_structure_is_prefilter() -> None:
    """Vérifie que build_qdrant_access_filter produit un filtre Qdrant sur groupe_acces."""
    user = authenticate_user("tech_pompes")
    q_filter = build_qdrant_access_filter(user)
    assert q_filter.must is not None and len(q_filter.must) == 1
    cond = q_filter.must[0]
    assert cond.key == "groupe_acces"
    assert cond.match.any == ["techniciens_pompes"]
    assert has_group_access(user, "techniciens_pompes;responsables")
    assert not has_group_access(user, "responsables")
