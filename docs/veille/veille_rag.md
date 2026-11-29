# Veille Technologique : État de l'art du RAG Multimodal pour la Documentation Technique Industrielle

**Projet :** MaintiDoc — Livrable 2  
**Auteures :** Leila Souiri & Marwa Ouabaid  
**Date :** Novembre 2026  

---

## 1. Introduction et enjeux du RAG multimodal industriel

Les systèmes de *Retrieval-Augmented Generation* (RAG) classiques reposent exclusivement sur l'extraction de texte brut et son indexation dense. Dans un contexte de maintenance industrielle (manuels constructeurs KSB, Grundfos, Kaeser, CompAir, fiches de contrôle scannées, schémas de tuyauterie et photographies terrain), cette approche montre rapidement ses limites :

1. **Hétérogénéité documentaire :** Les notices techniques combinent du texte narratif, des tableaux de couples de serrage ou de caractéristiques hydrauliques, des schémas vectoriels ou raster, ainsi que des documents scannés sans couche texte native.
2. **Requêtes visuelles terrain :** Un technicien face à une panne prend souvent une photo d'une plaque signalétique ou d'un pupitre de commande (voyant d'alarme) pour retrouver la procédure correspondante.
3. **Exigences de sécurité et de confidentialité :** L'accès aux documents est cloisonné par famille d'équipements ou niveau de responsabilité (RBAC). Un modèle d'IA ne doit jamais exposer d'information issue d'un document non autorisé, ni exécuter d'instructions malveillantes (*prompt injection*) cachées dans le corpus.
4. **Contraintes d'exécution locale :** Pour garantir la souveraineté des données industrielles, l'ensemble de la chaîne (OCR, embeddings texte, embeddings image, base vectorielle) doit pouvoir fonctionner localement sur CPU/GPU interne sans appel à des API cloud externes.

Cette veille synthétise les avancées récentes permettant de répondre à ces quatre défis.

---

## 2. Extraction documentaire et OCR local face aux approches « Vision-Only »

### 2.1 Pipeline hybride (Parsing structuré + OCR léger)
Pour les PDF natifs, des bibliothèques comme **PyMuPDF (`fitz`)** permettent d'extraire à la fois le texte par blocs ordonnés, les tableaux structurés (convertis en Markdown pour préserver l'alignement colonnes/valeurs) et les figures raster ou vectorielles avec leur contexte de légende.

Pour les PDF scannés ou les pages contenant majoritairement des images, un moteur **OCR local** reste indispensable dans une architecture CPU contrainte :
- **PP-OCRv3 / RapidOCR (ONNX Runtime)** [S10] combine une détection de texte légère (DBNet) et une reconnaissance SVTR exécutées sur ONNX Runtime. Son empreinte mémoire réduite (~0,3 à 0,5 Go RSS) et sa rapidité d'exécution sur CPU le rendent particulièrement adapté aux postes industriels sans GPU.
- **EasyOCR (PyTorch CRNN)** offre une bonne couverture multilingue mais nécessite l'environnement PyTorch complet et des temps d'inférence nettement supérieurs sur CPU, avec un téléchargement de modèles plus lourd.

### 2.2 L'alternative Vision-Language Retrieval : ColPali
L'article fondateur **ColPali** (Faysse et al., 2024) [S02] remet en question le pipeline traditionnel `PDF -> OCR -> Chunking -> Embedding`. ColPali encode directement chaque page rendue en image grâce à un Vision-Language Model (**PaliGemma-3B**) projeté dans un espace multi-vecteurs de type ColBERT (*Late Interaction* via l'opérateur MaxSim). Sur le benchmark *ViDoRe*, ColPali surpasse nettement les pipelines OCR classiques sur les documents riches en schémas et tableaux complexes.

**Positionnement pour MaintiDoc :** Bien que très prometteur, ColPali nécessite un VLM de ~3 milliards de paramètres (idéalement avec GPU et stockage important pour les multi-vecteurs de patchs). Sur une machine CPU à 16 Go de RAM, une architecture **bi-index (texte structuré + OCR RapidOCR + embeddings visuels CLIP)** offre le meilleur compromis entre précision, latence (< 1 s par requête) et sobriété matérielle, tout en préparant une évolution possible vers ColPali en phase industrielle.

---

## 3. Stratégies de découpage (*Chunking*) et représentations vectorielles

### 3.1 Chunking structuré des manuels techniques
Une étude comparative menée par **NVIDIA (2024)** [S08] montre qu'il n'existe pas de taille de *chunk* universelle : les requêtes factuelles précises (ex. valeur d'un couple de serrage, référence de pièce) bénéficient de fenêtres de **256 à 512 tokens** avec chevauchement modéré (~10-15 %), tandis que les questions globales nécessitent un contexte au niveau de la page. Le respect de la structure logique (limites de paragraphes, séparation des tableaux en Markdown intact) évite de couper une ligne de tableau de sa colonne d'en-tête.

### 3.2 Embeddings textuels multilingues
Le corpus MaintiDoc mêle principalement le français et l'anglais (ex. notices KSB/Grundfos). Deux familles de modèles ouverts se distinguent :
- **BGE-M3 (BAAI, 2024)** [S01] : modèle d'embedding unifié supportant plus de 100 langues, des contextes longs jusqu'à 8192 tokens et trois modes (dense 1024d, sparse lexical, multi-vecteur). Il constitue la référence académique actuelle mais pèse ~2,2 Go.
- **Modèles distillés multilingues (`paraphrase-multilingual-MiniLM-L12-v2`, 384d)** : basés sur la distillation de connaissances multilingues, ils offrent une latence d'indexation et de requête 5 à 10 fois plus rapide sur CPU tout en conservant un excellent rappel sémantique bilingue FR/EN.

### 3.3 Représentation texte-image multilingue (CLIP)
Depuis **CLIP** (Radford et al., 2021) [S03], l'alignement contrastif texte-image permet la recherche *zero-shot* d'images à partir de requêtes textuelles. Toutefois, le CLIP original est limité à l'anglais. Pour des requêtes de techniciens en français, deux solutions existent :
- **`clip-ViT-B-32-multilingual-v1`** [S04] : un encodeur textuel DistilBERT multilingue distillé pour produire les mêmes vecteurs 512d que l'encodeur visuel `clip-ViT-B-32`. Il permet d'interroger en français des schémas, plaques signalétiques et photos sans traduction préalable.
- **OpenCLIP (`ViT-B-32` / `xlm-roberta-base-ViT-B-32`)** : ré-entraînements ouverts sur LAION-2B/5B. Les variantes `ViT-B-32` anglaises (`laion2b_s34b_b79k`) présentent une baisse de rappel sur les requêtes purement françaises par rapport au modèle distillé multilingue.

---

## 4. Base vectorielle Qdrant, fusion RRF et contrôle d'accès préalable

### 4.1 Filtrage préalable dans HNSW (*Filterable HNSW*)
Un écueil classique de sécurité dans les systèmes RAG consiste à récupérer les *top-k* vecteurs globaux puis à filtrer les résultats selon les droits de l'utilisateur (*post-filtering*). Outre le risque de ne retourner aucun résultat si les meilleurs candidats sont interdits, cette approche peut exposer des métadonnées ou dégrader la qualité du graphe.

**Qdrant** implémente un algorithme **Filterable HNSW** [S05] : le filtre sur la charge utile (`groupe_acces` indexé en `KEYWORD`) est évalué **pendant** la traversée du graphe HNSW (*pre-filtering*). Ainsi, aucun point appartenant à un document interdit n'est candidat lors du calcul des plus proches voisins, ce qui garantit une isolation stricte entre `techniciens_pompes`, `techniciens_compresseurs` et `responsables`.

### 4.2 Fusion multimodale par Reciprocal Rank Fusion (RRF)
Lorsqu'une requête sollicite plusieurs canaux aux distributions de scores cosinus incompatibles (ex. embeddings textuels 384d/1024d vs similarité CLIP 512d sur requête texte et sur photo), une somme pondérée brute des scores est instable. La méthode **RRF** (Cormack et al., 2009 [S07] ; Qdrant Hybrid Queries [S06]) contourne ce problème en ne utilisant que les **rangs** :

$$\text{RRF}(d) = \sum_{c \in \text{canaux}} w_c \cdot \frac{1}{k + \text{rang}_c(d)}$$

Avec $k = 60$ et une pondération $w_{\text{photo}} > w_{\text{texte}}$ lorsqu'une photo est fournie, un élément pertinent remonté simultanément par la similarité visuelle et par la légende textuelle obtient mécaniquement un score supérieur.

---

## 5. Évaluation rigoureuse et perspectives pour le Livrable 3

L'évaluation d'un système RAG se décompose en deux étages (cf. **RAGAS**, Es et al., 2024 [S09]) :
1. **Évaluation du *Retriever* (Livrable 2) :** mesurée de manière déterministe via **Recall@5** (présence du bon document/page dans les 5 premiers résultats) et **MRR@10** (*Mean Reciprocal Rank*, valorisant le fait de placer la bonne source en rang 1), complétées par des tests d'isolation d'accès (0 fuite).
2. **Évaluation de la génération et de la robustesse (Livrable 3) :** fidélité (*Faithfulness*), détection des contradictions entre versions (v1 à 25 Nm vs v2 à 40 Nm) et résistance aux injections de prompt embarquées dans les documents.

### Synthèse des choix retenus pour MaintiDoc L2
| Composant | Choix retenu | Justification issue de la veille |
| :--- | :--- | :--- |
| **OCR local** | RapidOCR (ONNX) | Léger, rapide sur CPU, zéro dépendance cloud [S10] |
| **Chunking** | Structuré (~350 tokens) + tableaux Markdown | Préserve l'intégrité des tableaux et sections [S08] |
| **Embedding texte** | `paraphrase-multilingual-MiniLM-L12-v2` (384d) | Bilingue FR/EN, faible latence CPU, exécutable 100 % hors-ligne |
| **Embedding visuel** | `clip-ViT-B-32-multilingual-v1` + `clip-ViT-B-32` | Alignement natif requêtes françaises <-> images/schémas [S04] |
| **Base & sécurité** | Qdrant (`Filterable HNSW`) | Pré-filtrage strict sur `groupe_acces` avant recherche [S05] |
| **Fusion** | RRF pondéré ($k=60$) | Fusion robuste de 3 canaux hétérogènes [S06, S07] |
