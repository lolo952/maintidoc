"""Interface Streamlit de test pour la recherche multimodale et le contrôle d'accès MaintiDoc."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from PIL import Image

from src.acces.controle_acces import load_inventory_index, load_users
from src.config import get_settings
from src.recherche.search import MultimodalRetriever

st.set_page_config(
    page_title="MaintiDoc - RAG Multimodal ",
    page_icon="🔧",
    layout="wide",
)


@st.cache_resource
def load_retriever() -> MultimodalRetriever:
    return MultimodalRetriever(settings=get_settings(), lazy_visual=False)


settings = get_settings()
users = load_users(settings.users_config_path)
inventory = load_inventory_index(settings.inventaire_path)

st.title("🔧 MaintiDoc - Recherche Multimodale & Contrôle d'Accès")
st.caption("Recherche sémantique (BGE-M3) + visuelle (CLIP multilingue) fusionnée par RRF avec filtrage par groupes avant recherche.")

with st.sidebar:
    st.header("Profil utilisateur")
    selected_uid = st.selectbox(
        "Utilisateur connecté",
        options=list(users.keys()),
        format_func=lambda u: f"{u} — {users[u].role}",
    )
    active_user = users[selected_uid]
    st.info(f"**Nom :** {active_user.nom}\n\n**Groupes :** `{', '.join(active_user.groupes)}`")

    st.divider()
    mode = st.radio(
        "Configuration de recherche",
        options=["multimodal", "texte_seul"],
        format_func=lambda m: "Multimodal (Texte + Images / RRF)" if m == "multimodal" else "Texte seul (BGE-M3)",
    )
    top_k = st.slider("Nombre de résultats", min_value=1, max_value=10, value=5)

    st.divider()
    st.subheader("Test d'ouverture directe de document")
    test_doc_id = st.selectbox("Document cible", options=sorted(inventory.keys()))
    test_page = st.number_input("Page", min_value=1, max_value=60, value=1)
    if st.button("Tester ouverture protégée"):
        try:
            page_img = load_retriever().get_authorized_page_image(
                user_id=selected_uid,
                document_id=test_doc_id,
                page=int(test_page),
            )
            st.success(f"Accès autorisé : `{test_doc_id}` (p.{int(test_page)})")
            st.image(page_img, caption=f"{test_doc_id} — Page {int(test_page)}", use_container_width=True)
        except PermissionError as exc:
            st.error(f"⛔ 403 — {exc}")
        except Exception as exc:
            st.warning(str(exc))

col_q, col_img = st.columns([2, 1])
with col_q:
    question = st.text_area(
        "Question technique (en français)",
        value="Que signifie le voyant orange sur le pupitre du compresseur Kaeser ?",
        height=90,
    )
with col_img:
    uploaded_photo = st.file_uploader(
        "Photographie équipement (optionnelle)",
        type=["png", "jpg", "jpeg"],
    )
    sample_photos = {
        "Aucune": None,
        "Pupitre compresseur Kaeser (Sigma Control 2)": settings.corpus_dir / "images" / "photo_pupitre_comp_kaeser.png",
        "Plaque signalétique pompe Ebara": settings.corpus_dir / "images" / "photo_plaque_pompe_ebara.jpeg",
    }
    sample_choice = st.selectbox("Ou photo d'exemple du corpus", options=list(sample_photos.keys()))
    if uploaded_photo is not None:
        photo_pil = Image.open(uploaded_photo).convert("RGB")
    elif sample_photos[sample_choice] is not None and sample_photos[sample_choice].exists():
        photo_pil = Image.open(sample_photos[sample_choice]).convert("RGB")
    else:
        photo_pil = None
    if photo_pil is not None:
        st.image(photo_pil, caption="Photo jointe", width=220)

if st.button("🔍 Lancer la recherche", type="primary"):
    retriever = load_retriever()
    with st.spinner("Recherche vectorielle filtrée en cours..."):
        response = retriever.search(
            question=question,
            user_id=selected_uid,
            photo=photo_pil,
            mode=mode,
            top_k=top_k,
        )

    st.success(
        f"Mode `{response.mode}` | Utilisateur `{response.user_id}` "
        f"(groupes : `{', '.join(response.user_groupes)}`) | "
        f"{len(response.results)} résultats en {response.elapsed_ms:.1f} ms"
    )

    if not response.results:
        st.warning("Aucun document autorisé pertinent trouvé pour cette requête.")
    else:
        for hit in response.results:
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(
                        f"### #{hit.rank} — `{hit.document_id}` (page {hit.page}) · `{hit.type_element}`"
                    )
                    st.caption(
                        f"**Titre :** {hit.titre} | **Version :** {hit.version} | "
                        f"**Équipement :** {hit.equipement_id} | **Groupes :** `{', '.join(hit.groupe_acces)}` | "
                        f"**Score :** `{hit.score:.4f}` | **Canaux :** `{', '.join(hit.canaux)}`"
                    )
                    st.write(hit.extrait)
                with c2:
                    if hit.image_path and Path(hit.image_path).exists():
                        st.image(hit.image_path, caption=hit.element_id, use_container_width=True)
                    else:
                        try:
                            thumb = retriever.get_authorized_page_image(
                                user_id=selected_uid,
                                document_id=hit.document_id,
                                page=hit.page,
                                dpi=90,
                            )
                            st.image(thumb, caption=f"Aperçu p.{hit.page}", use_container_width=True)
                        except Exception:
                            st.caption("Pas de miniature")
