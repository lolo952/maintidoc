"""Script d'évaluation de la recherche MaintiDoc (texte seul vs multimodal RRF).

Calcule Recall@5 et MRR@10 sur eval/questions_test.csv pour les deux configurations
et exporte eval/resultats_evaluation.csv.

Usage :
    python scripts/evaluer_recherche.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.acces.controle_acces import authenticate_user, has_group_access, load_inventory_index
from src.config import get_settings
from src.recherche.search import MultimodalRetriever


def parse_expected(raw: str) -> list[tuple[str, int | None]]:
    """Parse 'doc_id p.12; doc_id2 p.3' en liste de (document_id, page)."""
    raw_s = raw.strip()
    if not raw_s or raw_s.lower().startswith("aucun"):
        return []
    targets: list[tuple[str, int | None]] = []
    for part in re.split(r"[;|]", raw_s):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^([^\s]+)\s+p\.?\s*(\d+)$", part, re.IGNORECASE)
        if m:
            targets.append((m.group(1).strip(), int(m.group(2))))
        else:
            targets.append((part, None))
    return targets


def hit_matches(hit_doc_id: str, hit_page: int, targets: list[tuple[str, int | None]]) -> bool:
    """Vérifie si un résultat correspond à l'un des éléments attendus."""
    for doc_id, page in targets:
        if hit_doc_id == doc_id and (page is None or hit_page == page):
            return True
    return False


def compute_metrics_for_hits(hits: list, targets: list[tuple[str, int | None]]) -> tuple[bool, float]:
    """Retourne (hit_at_5, reciprocal_rank_at_10)."""
    if not targets:
        return False, 0.0
    hit5 = False
    rr10 = 0.0
    for idx, h in enumerate(hits[:10], start=1):
        if hit_matches(h.document_id, h.page, targets):
            if idx <= 5:
                hit5 = True
            if rr10 == 0.0:
                rr10 = 1.0 / idx
            break
    return hit5, rr10


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation de recherche MaintiDoc (L2).")
    parser.add_argument("--questions", default="eval/questions_test.csv", help="CSV des questions.")
    parser.add_argument("--out", default="eval/resultats_evaluation.csv", help="CSV de résultats.")
    args = parser.parse_args()

    settings = get_settings()
    retriever = MultimodalRetriever(settings=settings, lazy_visual=False)
    inv = load_inventory_index(settings.inventaire_path)

    with open(args.questions, "r", encoding="utf-8-sig", newline="") as f:
        questions = list(csv.DictReader(f))

    rows_out: list[dict] = []
    retrieval_scores_txt: list[tuple[bool, float]] = []
    retrieval_scores_mm: list[tuple[bool, float]] = []
    access_checks: list[bool] = []

    for q in questions:
        qid = q["question_id"]
        q_text = q["question"]
        photo_rel = (q.get("photo") or "").strip()
        user_id = q["utilisateur"].strip()
        expected_raw = q["elements_attendus"].strip()
        qtype = q["type_question"].strip()

        photo_path = None
        if photo_rel:
            p = Path(photo_rel)
            if not p.exists():
                p = ROOT_DIR / photo_rel
            if not p.exists():
                p = settings.corpus_dir / photo_rel
            photo_path = p if p.exists() else None

        targets = parse_expected(expected_raw)
        user = authenticate_user(user_id, settings.users_config_path)

        resp_txt = retriever.search(
            question=q_text,
            user_id=user_id,
            photo=None,
            mode="texte_seul",
            top_k=10,
        )
        resp_mm = retriever.search(
            question=q_text,
            user_id=user_id,
            photo=photo_path,
            mode="multimodal",
            top_k=10,
        )

        # Contrôle de non-fuite sur tous les résultats remontés
        all_hits = resp_txt.results + resp_mm.results
        no_leak = all(
            has_group_access(user, inv[h.document_id]["groupe_acces"])
            for h in all_hits
            if h.document_id in inv
        )
        access_checks.append(no_leak)

        hit5_txt, rr10_txt = compute_metrics_for_hits(resp_txt.results, targets)
        hit5_mm, rr10_mm = compute_metrics_for_hits(resp_mm.results, targets)

        if targets:
            retrieval_scores_txt.append((hit5_txt, rr10_txt))
            retrieval_scores_mm.append((hit5_mm, rr10_mm))

        def fmt_top5(hits: list) -> str:
            return " | ".join(f"{h.document_id} p.{h.page} ({h.type_element})" for h in hits[:5])

        top1_txt = f"{resp_txt.results[0].document_id} p.{resp_txt.results[0].page}" if resp_txt.results else "aucun"
        top1_mm = f"{resp_mm.results[0].document_id} p.{resp_mm.results[0].page}" if resp_mm.results else "aucun"

        rows_out.append(
            {
                "question_id": qid,
                "type_question": qtype,
                "utilisateur": user_id,
                "has_photo": "oui" if photo_path else "non",
                "elements_attendus": expected_raw,
                "top1_texte": top1_txt,
                "top5_texte": fmt_top5(resp_txt.results),
                "hit5_texte": "N/A (acces)" if not targets else ("oui" if hit5_txt else "non"),
                "rr10_texte": "N/A" if not targets else f"{rr10_txt:.4f}",
                "top1_multimodal": top1_mm,
                "top5_multimodal": fmt_top5(resp_mm.results),
                "hit5_multimodal": "N/A (acces)" if not targets else ("oui" if hit5_mm else "non"),
                "rr10_multimodal": "N/A" if not targets else f"{rr10_mm:.4f}",
                "statut_acces": "OK (0 fuite)" if no_leak else "ECHEC FUITE",
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    n_ret = len(retrieval_scores_txt)
    recall5_txt = sum(1 for h, _ in retrieval_scores_txt if h) / n_ret if n_ret else 0.0
    mrr10_txt = sum(r for _, r in retrieval_scores_txt) / n_ret if n_ret else 0.0
    recall5_mm = sum(1 for h, _ in retrieval_scores_mm if h) / n_ret if n_ret else 0.0
    mrr10_mm = sum(r for _, r in retrieval_scores_mm) / n_ret if n_ret else 0.0

    summary = {
        "total_questions": len(questions),
        "questions_recherche_evaluees": n_ret,
        "questions_acces_refuse": len(questions) - n_ret,
        "controles_acces_sans_fuite": sum(1 for x in access_checks if x),
        "texte_seul": {
            "Recall@5": round(recall5_txt, 4),
            "MRR@10": round(mrr10_txt, 4),
        },
        "multimodal": {
            "Recall@5": round(recall5_mm, 4),
            "MRR@10": round(mrr10_mm, 4),
        },
    }
    with open(out_path.parent / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== Résumé Évaluation MaintiDoc ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
