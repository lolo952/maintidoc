# Diagrammes d'Architecture — MaintiDoc Livrable 2

## 1. Pipeline d'Ingestion & Indexation Multimodale

```mermaid
flowchart LR
    C["Corpus (37 docs)\ninventaire.csv"] --> E["Extracteur PyMuPDF\n(Texte, Tableaux MD, Figures)"]
    E -->|"PDF scanné / < 40 car."| OCR["RapidOCR (ONNX)\nExtraction texte"]
    E -->|"Texte + Tableaux"| CH["Chunking structuré\n(~350 tokens, overlap 50)"]
    OCR --> CH
    CH --> ET["Encodeur Texte\nparaphrase-multilingual-MiniLM-L12-v2 (384d)"]
    E -->|"Figures, Schémas, Photos"| EV["Encodeur Visuel\nCLIP-ViT-B-32 (512d)"]
    ET --> QT[("Qdrant: maintidoc_texte\nIndex payload: groupe_acces")]
    EV --> QV[("Qdrant: maintidoc_visuel\nIndex payload: groupe_acces")]
```

## 2. Chaîne de Recherche Multimodale & Contrôle d'Accès Préalable

```mermaid
flowchart TD
    U["Requête Utilisateur\n(user_id + question + photo?)"] --> AUTH["Authentification\nconfig/utilisateurs.yaml"]
    AUTH -->|"UserContext.groupes"| FLT["Filtre Qdrant MatchAny\ngroupe_acces IN user.groupes"]
    U -->|"Question texte"| QT_ENC["Vecteur Texte (384d)"]
    U -->|"Question texte"| QC_ENC["Vecteur CLIP Texte (512d)"]
    U -->|"Photo terrain"| QI_ENC["Vecteur CLIP Image (512d)"]

    FLT -->|"Pré-filtrage HNSW"| Q1["Top-20 Texte"]
    QT_ENC --> Q1
    FLT -->|"Pré-filtrage HNSW"| Q2["Top-20 Visuel-Texte"]
    QC_ENC --> Q2
    FLT -->|"Pré-filtrage HNSW"| Q3["Top-20 Visuel-Photo"]
    QI_ENC --> Q3

    Q1 --> RRF["Fusion RRF pondérée (k=60)\nw_texte=1.0, w_vis_txt=0.9, w_photo=1.25"]
    Q2 --> RRF
    Q3 --> RRF
    RRF --> RES["Top-K Résultats Autorisés\n(0 fuite garantie)"]
```
