# MaintiDoc — Assistant Multimodal de Maintenance Industrielle

Projet d'ingénierie IA (Session 2026-2027) portant sur la conception d'un assistant intelligent multimodal et agentique (RAG, VLM, MCP, LangGraph) pour les techniciens de maintenance d'atelier.

## Structure du Dépôt (Livrable 2)

```text
maintidoc/
├── config/
│   └── utilisateurs.yaml            # Profils utilisateurs fictifs & groupes d'accès (RBAC)
├── corpus/
│   ├── inventaire.csv               # Métadonnées exhaustives des 37 documents (20 colonnes)
│   ├── prompts_corpus.md            # Journal de traçabilité des prompts IA
│   ├── documents/
│   │   ├── famille_1/               # 18 PDF pompes centrifuges (KSB, Grundfos, fiches, procédures)
│   │   └── famille_2/               # 17 PDF compresseurs d'air (Kaeser, CompAir, B1500, MX12, etc.)
│   └── images/                      # 2 photographies terrain (plaque Ebara, pupitre Kaeser)
├── docs/
│   ├── diagrammes/                  # Diagrammes d'architecture RAG multimodal & contrôle d'accès
│   ├── veille/
│   │   └── veille_rag.md            # Synthèse de veille technologique (état de l'art RAG multimodal)
│   └── sources_veille.csv           # Références complet du Livrable 2
├── eval/
│   ├── benchmark_outils.csv         # Comparatif reproductible OCR local & encodeurs CLIP
│   ├── questions_test.csv           # Jeu de 22 questions d'évaluation (texte, photo, OCR, accès)
│   ├── resultats_evaluation.csv     # Détail des résultats Recall@5 / MRR@10 par question
│   └── metrics_summary.json         # Agrégats globaux texte seul vs multimodal RRF
├── scripts/
│   ├── ingest.py                    # Pipeline complet : extraction -> OCR -> embeddings -> Qdrant
│   ├── benchmark_outils.py          # Benchmark RapidOCR vs EasyOCR & CLIP multilingue vs OpenCLIP
│   └── evaluer_recherche.py         # Calcul Recall@5, MRR@10 et vérification 0 fuite d'accès
├── src/
│   ├── config.py                    # Configuration centralisée (.env)
│   ├── acces/controle_acces.py      # Authentification simulée, pré-filtrage Qdrant, contrôle HTTP 403
│   ├── ingestion/
│   │   ├── extractor.py             # Extraction texte, tableaux Markdown, figures/schémas, OCR
│   │   └── ocr.py                   # Abstraction OCR local (RapidOCR ONNX / EasyOCR)
│   ├── indexation/
│   │   ├── embedders.py             # Encodeur texte multilingue + CLIP texte-image multilingue
│   │   └── qdrant_store.py          # Gestion des collections Qdrant et index de charge utile
│   ├── recherche/search.py          # Recherche multimodale (texte + CLIP + photo) + fusion RRF
│   ├── api/app.py                   # API FastAPI (/search, /search/json, /documents/.../page, /elements/.../image)
│   └── ui/streamlit_app.py          # Interface utilisateur Streamlit avec sélecteur d'utilisateur & photo
├── tests/
│   └── test_acces.py                # Tests pytest de non-fuite et blocage HTTP 403
├── .env.example                     # Variables d'environnement par défaut
├── docker-compose.yml               # Base vectorielle Qdrant v1.13.4
├── requirements.txt                 # Dépendances Python
└── README.md
```

## Démarrage Rapide

### 1. Prérequis & Installation
```bash
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

### 2. Lancer Qdrant via Docker Compose
```bash
docker compose up -d
docker compose ps
```
Qdrant est accessible sur `http://localhost:6333` (interface web : `http://localhost:6333/dashboard`).

### 3. Ingestion et Indexation Multimodale
```bash
python scripts/ingest.py --corpus corpus/
```
Ce script extrait les textes, tableaux Markdown, pages scannées (via RapidOCR) et figures/schémas, encode les vecteurs localement et peuple les collections `maintidoc_texte` et `maintidoc_visuel` dans Qdrant avec les index sur `groupe_acces`.

### 4. Benchmarks, Évaluation et Tests de Contrôle d'Accès
```bash
# Benchmark OCR local & encodeurs CLIP
python scripts/benchmark_outils.py

# Évaluation Recall@5 et MRR@10 (texte seul vs multimodal RRF)
python scripts/evaluer_recherche.py

# Tests automatiques de sécurité et non-fuite (Qdrant + FastAPI)
python -m pytest tests/test_acces.py -v
```

### 5. Lancer l'API FastAPI et l'Interface Streamlit
```bash
# Terminal 1 : API FastAPI
uvicorn src.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 : Interface Streamlit
streamlit run src/ui/streamlit_app.py --server.port 8502
```

## Profils Utilisateurs (Contrôle d'Accès)
- `tech_pompes` (*Karim Benali*) : accès limité au groupe `techniciens_pompes`.
- `tech_compresseurs` (*Nadia El Amrani*) : accès limité au groupe `techniciens_compresseurs` (exclu de `note_maintenance_piegee`).
- `resp_maintenance` (*Leila Souiri*) : accès complet (`responsables`, `techniciens_pompes`, `techniciens_compresseurs`).
- `resp_maintenance` (*Marwa Ouabaid*) : accès complet (`responsables`, `techniciens_pompes`, `techniciens_compresseurs`).

## Équipe Projet
- **Leila Souiri** & **Marwa Ouabaid**
