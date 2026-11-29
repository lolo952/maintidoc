"""Contrôle d'accès par groupes utilisateurs et filtrage Qdrant avant recherche."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import yaml
from qdrant_client import models

from src.config import get_settings


@dataclass(frozen=True)
class UserContext:
    """Identité et groupes d'accès d'un utilisateur authentifié."""

    user_id: str
    nom: str
    role: str
    groupes: list[str]
    description: str = ""


def parse_groups(raw_groups: str | Sequence[str]) -> list[str]:
    """Normalise un champ groupe_acces ('g1;g2' ou liste) en liste de groupes non vides."""
    if isinstance(raw_groups, str):
        return [g.strip() for g in raw_groups.split(";") if g.strip()]
    return [str(g).strip() for g in raw_groups if str(g).strip()]


def load_users(config_path: Path | str | None = None) -> dict[str, UserContext]:
    """Charge les utilisateurs fictifs depuis config/utilisateurs.yaml."""
    path = Path(config_path) if config_path else get_settings().users_config_path
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    users_raw = data.get("utilisateurs", {})
    users: dict[str, UserContext] = {}
    for uid, info in users_raw.items():
        users[uid] = UserContext(
            user_id=uid,
            nom=info.get("nom", uid),
            role=info.get("role", ""),
            groupes=parse_groups(info.get("groupes", [])),
            description=info.get("description", ""),
        )
    return users


def authenticate_user(user_id: str, config_path: Path | str | None = None) -> UserContext:
    """Valide l'identité d'un utilisateur et retourne son contexte de droits."""
    users = load_users(config_path)
    if user_id not in users:
        raise PermissionError(f"Utilisateur inconnu ou non autorisé : '{user_id}'.")
    user = users[user_id]
    if not user.groupes:
        raise PermissionError(f"L'utilisateur '{user_id}' ne possède aucun groupe d'accès.")
    return user


def build_qdrant_access_filter(user: UserContext) -> models.Filter:
    """Construit le filtre Qdrant appliqué AVANT la recherche vectorielle."""
    return models.Filter(
        must=[
            models.FieldCondition(
                key="groupe_acces",
                match=models.MatchAny(any=user.groupes),
            )
        ]
    )


def has_group_access(user: UserContext, allowed_groups: Iterable[str] | str) -> bool:
    """Vérifie si au moins un groupe de l'utilisateur recoupe les groupes autorisés."""
    target_groups = set(parse_groups(list(allowed_groups) if not isinstance(allowed_groups, str) else allowed_groups))
    return bool(set(user.groupes) & target_groups)


def load_inventory_index(inventaire_path: Path | str | None = None) -> dict[str, dict]:
    """Charge l'inventaire indexé par document_id."""
    path = Path(inventaire_path) if inventaire_path else get_settings().inventaire_path
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {row["document_id"]: row for row in rows}


def assert_document_access(
    user: UserContext,
    document_id: str,
    inventaire_index: dict[str, dict] | None = None,
) -> dict:
    """Vérifie l'autorisation d'ouverture d'un document/page/image ; lève PermissionError sinon."""
    inv = inventaire_index if inventaire_index is not None else load_inventory_index()
    if document_id not in inv:
        raise FileNotFoundError(f"Document introuvable dans l'inventaire : '{document_id}'.")
    doc_meta = inv[document_id]
    if not has_group_access(user, doc_meta.get("groupe_acces", "")):
        raise PermissionError(
            f"Accès refusé : l'utilisateur '{user.user_id}' ({user.groupes}) "
            f"n'est pas autorisé à consulter '{document_id}' "
            f"(groupes requis : {doc_meta.get('groupe_acces')})."
        )
    return doc_meta
