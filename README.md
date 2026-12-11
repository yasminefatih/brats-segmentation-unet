# Segmentation de tumeurs cérébrales BraTS : U-Net, Attention U-Net et U-Net++

Projet de Master BDSI (FSDM Fès) : segmentation d'IRM cérébrales du jeu **BraTS 2020** et comparaison de **trois architectures** entraînées dans des conditions identiques.

## Objectif

Segmenter automatiquement trois sous-régions tumorales à partir de 4 modalités IRM (FLAIR, T1, T1ce, T2) :

| Région | Description |
|---|---|
| **WT** | Whole Tumor : toute la tumeur |
| **TC** | Tumor Core : le noyau tumoral |# Segmentation de tumeurs cérébrales sur IRM multimodales — BraTS 2020

**Comparaison de trois architectures de Deep Learning : U-Net, Attention U-Net et U-Net++**

Projet réalisé dans le cadre du Master **Big Data et Systèmes Intelligents (BDSI)** à la Faculté des Sciences Dhar El Mahraz (FSDM), Université Sidi Mohamed Ben Abdellah, Fès.

---

## 1. Présentation du projet

La segmentation automatique des tumeurs cérébrales à partir d'images d'imagerie par résonance magnétique (IRM) constitue une tâche importante en imagerie médicale.

Ce projet consiste à développer et comparer trois architectures de Deep Learning pour segmenter automatiquement les différentes régions tumorales à partir du dataset **BraTS 2020**.

Les architectures étudiées sont :

- **U-Net** : architecture Encoder-Decoder avec Skip Connections.
- **Attention U-Net** : U-Net intégrant des mécanismes d'attention pour filtrer les caractéristiques pertinentes.
- **U-Net++** : architecture utilisant des connexions denses et imbriquées (Nested Dense Skip Connections).

L'objectif est de comparer leurs performances de segmentation ainsi que leur complexité et leur coût de calcul, dans des conditions expérimentales identiques.

### Vue d'ensemble du projet

![Carte mentale du projet](docs/schemas/carte_mentale_BraTS.png)

### Architecture globale du projet

Schéma Mermaid du flux complet, des données brutes jusqu'aux résultats (rendu automatiquement par GitHub).

```mermaid
flowchart TD
    subgraph DATA["1. Données et prétraitement"]
        A["Dataset BraTS 2020<br/>494 dossiers patients"] --> B{"Segmentation<br/>présente ?"}
        B -- "non" --> X["Patient ignoré"]
        B -- "oui" --> C["Prétraitement<br/>Z-score · recadrage 160×160 · 75 coupes"]
        C --> D["Tenseurs X et Y<br/>X : 75×4×160×160<br/>Y : 75×3×160×160"]
        D --> E["Cache .npy<br/>369 patients utilisables"]
    end

    subgraph SPLIT["2. Split par patient et DataLoaders"]
        F["Mélange des identifiants<br/>graine 42"] --> G["Train<br/>259 patients · 19 425 coupes"]
        F --> H["Validation<br/>55 patients · 4 125 coupes"]
        F --> I["Test<br/>55 patients · 4 125 coupes"]
        G --> L1["dl_tr<br/>batch 16 · shuffle=True"]
        H --> L2["dl_va<br/>batch 16 · shuffle=False"]
        I --> L3["dl_te<br/>batch 16 · shuffle=False"]
    end

    subgraph MODELS["3. Entraînement des trois modèles"]
        M1["U-Net"]
        M2["Attention U-Net"]
        M3["U-Net++"]
    end

    E --> F
    L1 --> M1 & M2 & M3
    M1 & M2 & M3 --> BEST["Meilleur checkpoint<br/>choisi sur la validation"]
    L2 --> BEST
    BEST --> EVAL["4. Évaluation sur le test"]
    L3 --> EVAL
    EVAL --> RES["5. Résultats<br/>Dice · IoU · précision · rappel<br/>matrices de confusion"]

    classDef data fill:#e3eefb,stroke:#2f6fb0,color:#1f2933;
    classDef split fill:#fff4dc,stroke:#b88a1e,color:#1f2933;
    classDef model fill:#e6f4ea,stroke:#2f8a4a,color:#1f2933;
    classDef result fill:#efe9f8,stroke:#6b4fa3,color:#1f2933;
    classDef bad fill:#fbe9e7,stroke:#c0504d,color:#1f2933;
    class A,C,D,E data;
    class F,G,H,I,L1,L2,L3 split;
    class M1,M2,M3,BEST model;
    class EVAL,RES result;
    class X bad;
```

## 2. Objectif de segmentation

Le système utilise quatre modalités IRM en entrée :

- FLAIR
- T1
- T1ce
- T2

Il prédit trois sous-régions tumorales :

| Région | Description |
|---|---|
| **WT** | Whole Tumor : région tumorale complète. |
| **TC** | Tumor Core : noyau tumoral. |
| **ET** | Enhancing Tumor : région tumorale rehaussée. |

Les masques binaires sont construits à partir des labels originaux du dataset BraTS 2020 :

| Label original | Signification |
|---|---|
| 0 | Background |
| 1 | Nécrose et tissu non rehaussé |
| 2 | Œdème péritumoral |
| 4 | Tumeur rehaussée |

Les régions sont définies comme suit :

- WT = labels {1, 2, 4}
- TC = labels {1, 4}
- ET = label {4}

## 3. Dataset et prétraitement

Le projet utilise le dataset [BraTS 2020 — Training and Validation](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation).

Le prétraitement comprend :

1. Chargement des quatre modalités IRM.
2. Normalisation Z-score calculée sur les voxels non nuls.
3. Extraction de 75 coupes axiales par patient (indices 40 à 114).
4. Recadrage des images de 240 × 240 à 160 × 160 pixels.
5. Construction des trois masques binaires WT, TC et ET.

### Dimensions des données

| Élément | Dimensions |
|---|---|
| Entrée du modèle | 4 × 160 × 160 |
| Sortie du modèle | 3 × 160 × 160 |
| Coupes par patient | 75 |

### Répartition des données

Le découpage est effectué au niveau des patients, et non des coupes, afin d'éviter la fuite de données (Data Leakage).

| Ensemble | Patients | Coupes |
|---|---:|---:|
| Entraînement | 259 | 19 425 |
| Validation | 55 | 4 125 |
| Test | 55 | 4 125 |
| **Total** | **369** | **27 675** |

La graine utilisée pour le découpage est fixée à 42.

### Schémas du pipeline de données

**Prétraitement : pipeline détaillé et commenté**

![Pipeline de prétraitement commenté](docs/schemas/pipeline_pretraitement_BraTS_commente.png)

**Découpage par patient, Datasets et DataLoaders**

![Split, Datasets et DataLoaders](docs/schemas/schema_split_dataloaders_BraTS.png)

## 4. Architectures comparées

| Modèle | Principe architectural | Paramètres |
|---|---|---:|
| U-Net | Encodeur, décodeur et Skip Connections | 7,763 M |
| Attention U-Net | Attention Gates sur les Skip Connections | 7,852 M |
| U-Net++ | Connexions denses et imbriquées | 9,160 M |

Les trois architectures utilisent quatre canaux d'entrée correspondant aux modalités IRM et trois canaux de sortie correspondant aux régions WT, TC et ET.

### Schéma des trois architectures

```mermaid
flowchart LR
    IN["Entrée<br/>4 × 160 × 160<br/>FLAIR · T1ce · T1 · T2"]

    subgraph UNET["U-Net · 7,76 M paramètres"]
        direction LR
        E1["Encodeur<br/>32 → 64 → 128 → 256"] --> B1["Goulot<br/>512"] --> D1["Décodeur<br/>256 → 128 → 64 → 32"]
        E1 -. "skip connections" .-> D1
    end

    subgraph ATT["Attention U-Net · 7,85 M paramètres"]
        direction LR
        E2["Encodeur<br/>32 → 64 → 128 → 256"] --> B2["Goulot<br/>512"] --> D2["Décodeur<br/>256 → 128 → 64 → 32"]
        E2 -. "skip connections<br/>filtrées par attention" .-> D2
    end

    subgraph PP["U-Net++ · 9,16 M paramètres"]
        direction LR
        E3["Encodeur<br/>colonne 0"] --> N3["Blocs intermédiaires denses<br/>X i,j (colonnes 1 à 3)"] --> D3["Sortie du bloc X 0,4"]
    end

    OUT["Sortie<br/>3 × 160 × 160<br/>WT · TC · ET"]

    IN --> E1
    IN --> E2
    IN --> E3
    D1 --> OUT
    D2 --> OUT
    D3 --> OUT

    classDef enc fill:#e3eefb,stroke:#2f6fb0,color:#1f2933;
    classDef mid fill:#efe9f8,stroke:#6b4fa3,color:#1f2933;
    classDef dec fill:#e6f4ea,stroke:#2f8a4a,color:#1f2933;
    classDef io fill:#f2f2f2,stroke:#7a7a7a,color:#1f2933;
    class E1,E2,E3 enc;
    class B1,B2,N3 mid;
    class D1,D2,D3 dec;
    class IN,OUT io;
```

## 5. Configuration de l'entraînement

Les modèles sont entraînés avec une configuration commune afin de permettre une comparaison équitable.

| Paramètre | Configuration |
|---|---|
| Fonction de perte | BCE + Dice Loss |
| Optimiseur | AdamW |
| Learning Rate initial | 1e-3 |
| Weight Decay | 1e-4 |
| Scheduler | Cosine Annealing |
| Nombre d'époques | 15 |
| Batch Size | 16 |
| Précision | Mixed Precision (AMP) |
| Sélection du meilleur modèle | Dice moyen sur la validation |

Le meilleur checkpoint de chaque architecture est sélectionné à partir des performances obtenues sur l'ensemble de validation.

L'ensemble de test est réservé à l'évaluation finale et n'intervient pas dans l'entraînement ni dans la sélection des checkpoints.

## 6. Résultats expérimentaux

L'évaluation finale est réalisée sur un ensemble de test indépendant comprenant 55 patients.

### 6.1 Dice moyen par patient

Les résultats sont présentés sous la forme moyenne ± écart-type.

| Modèle | WT | TC | ET |
|---|---:|---:|---:|
| U-Net | 0,910 ± 0,073 | 0,776 ± 0,282 | 0,764 ± 0,245 |
| Attention U-Net | **0,914 ± 0,064** | 0,799 ± 0,263 | **0,772 ± 0,241** |
| U-Net++ | **0,914 ± 0,068** | **0,811 ± 0,247** | 0,765 ± 0,263 |

### 6.2 Dice cumulé

Le Dice cumulé est calculé à partir des TP, FP et FN agrégés sur l'ensemble des patients de test.

| Modèle | WT | TC | ET |
|---|---:|---:|---:|
| U-Net | 0,922 | 0,874 | 0,839 |
| Attention U-Net | 0,926 | 0,884 | 0,849 |
| U-Net++ | **0,927** | **0,891** | **0,850** |

### 6.3 Complexité et temps d'entraînement

| Modèle | Paramètres | Temps d'entraînement |
|---|---:|---:|
| U-Net | 7,763 M | 23,06 min |
| Attention U-Net | 7,852 M | 27,27 min |
| U-Net++ | 9,160 M | 79,70 min |

### 6.4 Analyse comparative

Les résultats montrent que les trois architectures obtiennent des performances globalement proches, avec des différences selon la région tumorale.

- **U-Net** présente le temps d'entraînement le plus faible et constitue une architecture de référence efficace.
- **Attention U-Net** améliore les résultats du U-Net classique en Dice cumulé pour les trois régions, avec un coût de calcul modéré.
- **U-Net++** obtient les meilleurs Dice cumulés pour WT, TC et ET, ainsi que le meilleur Dice moyen par patient pour TC. Cependant, son temps d'entraînement est nettement supérieur.

L'Attention U-Net représente un compromis intéressant entre performances et coût de calcul, tandis que U-Net++ obtient les meilleurs résultats en Dice cumulé.

Ces résultats sont descriptifs et ne permettent pas, à eux seuls, de conclure à une différence statistiquement significative entre les architectures.

## 7. Visualisation des résultats

Les visualisations produites au cours des expériences sont disponibles dans le dossier `results/`.

### Courbes d'entraînement

Suivi de l'évolution des pertes et des performances pendant les phases d'entraînement et de validation.

![Courbes d'entraînement](results/courbes.png)

### Matrices de confusion

Analyse des prédictions correctes et des erreurs de segmentation pour les différentes régions tumorales.

![Matrices de confusion](results/matrices_confusion.png)

### Exemples de prédictions

Comparaison visuelle entre les masques de référence (Ground Truth) et les masques prédits par les architectures étudiées.

![Exemples de prédictions](results/predictions.png)

### Tableau complet des métriques

Les résultats détaillés comprenant Dice, IoU, Precision, Recall et Specificity sont disponibles dans :

[**Consulter le tableau comparatif complet**](results/comparaison_modeles.csv)

## 8. Métriques d'évaluation

Plusieurs métriques sont utilisées pour évaluer la qualité de la segmentation :

| Métrique | Description |
|---|---|
| Dice Score | Mesure le chevauchement entre la prédiction et la vérité terrain. |
| IoU | Mesure le rapport entre l'intersection et l'union des régions. |
| Precision | Mesure la proportion de pixels prédits positifs qui sont corrects. |
| Recall | Mesure la proportion de pixels tumoraux réellement détectés. |
| Specificity | Mesure la proportion de pixels négatifs correctement identifiés. |

Deux approches sont utilisées pour le calcul du Dice :

- **Dice cumulé :** calculé à partir des compteurs TP, FP et FN agrégés sur tous les patients.
- **Dice par patient :** calculé individuellement pour chaque patient, puis présenté sous la forme moyenne ± écart-type.

Pour les moyennes par patient, les patients dont la région est absente du masque de référence sont exclus du calcul correspondant.

### Schéma du calcul des métriques

```mermaid
flowchart LR
    P["Prédiction du modèle<br/>logit positif = tumeur"] --> C["Compteurs par patient et par région<br/>TP · FP · FN · TN"]
    C --> S["Somme sur tous les patients"] --> DC["Dice cumulé"]
    C --> PP["Métriques par patient<br/>Dice · IoU · précision · rappel · spécificité"] --> MS["Moyenne ± écart-type<br/>patients sans la région exclus"]
    C --> CM["Matrices de confusion<br/>par région"]

    classDef a fill:#e3eefb,stroke:#2f6fb0,color:#1f2933;
    classDef b fill:#e6f4ea,stroke:#2f8a4a,color:#1f2933;
    classDef c fill:#efe9f8,stroke:#6b4fa3,color:#1f2933;
    class P,C a;
    class S,PP b;
    class DC,MS,CM c;
```

## 9. Structure du dépôt

```text
.
├── notebooks/
│   └── BraTS_3_architectures.ipynb
│
├── results/
│   ├── comparaison_modeles.csv
│   ├── courbes.png
│   ├── matrices_confusion.png
│   └── predictions.png
│
├── docs/
│   ├── rapport/
│   │   └── rapport_BraTS.tex
│   └── schemas/
│       ├── carte_mentale_BraTS.png
│       ├── pipeline_pretraitement_BraTS_commente.png
│       └── schema_split_dataloaders_BraTS.png
│
├── requirements.txt
└── README.md
```

## 10. Reproduire les expériences

Les données BraTS ne sont pas incluses dans ce dépôt en raison de leur taille et de leurs conditions d'utilisation.

### Prérequis

- Python 3
- Jupyter Notebook
- PyTorch
- NumPy
- Pandas
- NiBabel
- Matplotlib
- Un environnement avec GPU recommandé

### Installation

Cloner le dépôt :

```bash
git clone https://github.com/yasminefatih/brats-segmentation-unet.git
cd brats-segmentation-unet
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

### Exécution sur Kaggle

1. Ouvrir [Kaggle](https://www.kaggle.com/).
2. Créer un Notebook et activer un GPU.
3. Ajouter le dataset `awsaf49/brats20-dataset-training-validation`.
4. Importer le notebook `notebooks/BraTS_3_architectures.ipynb`.
5. Exécuter les cellules dans l'ordre.

Le temps total estimé pour le prétraitement et l'entraînement des trois modèles est d'environ **2 h 20 sur un GPU T4**. Cette durée peut varier selon les conditions d'exécution.

## 11. Limites et perspectives

### Limites

- Les architectures utilisées réalisent une segmentation 2D et ne prennent pas directement en compte le contexte volumique 3D.
- L'entraînement est limité à 15 époques.
- L'expérience repose sur un seul découpage des données et une seule graine.
- Aucun test statistique de significativité n'a été réalisé.
- Certaines configurations tumorales atypiques restent difficiles à segmenter.

### Perspectives

Plusieurs améliorations peuvent être envisagées :

- Explorer des architectures 3D ou 2.5D pour exploiter le contexte spatial.
- Augmenter le nombre d'époques et optimiser les hyperparamètres.
- Ajouter des techniques de Data Augmentation.
- Réaliser une validation croisée (Cross-Validation).
- Effectuer des tests statistiques pour comparer les architectures.
- Étudier des méthodes d'explicabilité pour mieux comprendre les prédictions.

## 12. Auteure

**Yasmine Fatih**

Master Big Data et Systèmes Intelligents (BDSI)  
Faculté des Sciences Dhar El Mahraz (FSDM)  
Université Sidi Mohamed Ben Abdellah — Fès, Maroc.

## 13. Référence du dataset

**BraTS 2020 — Multimodal Brain Tumor Segmentation Challenge**

Dataset utilisé : [BraTS 2020 Training and Validation — Kaggle](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation).

Les données sont soumises à leurs conditions de licence et d'utilisation respectives.

| **ET** | Enhancing Tumor : la partie rehaussante |

## Architectures comparées

| Modèle | Idée | Paramètres | Temps d'entraînement |
|---|---|---|---|
| U-Net | encodeur, décodeur et skip connections | 7,76 M | 23 min |
| Attention U-Net | porte d'attention sur les skip connections | 7,85 M | 27 min |
| U-Net++ | skip connections denses et imbriquées | 9,16 M | 80 min |

## Résultats (jeu de test, 55 patients)

Dice par patient (moyenne ± écart-type) :

| Modèle | WT | TC | ET |
|---|---|---|---|
| U-Net | 0,910 ± 0,073 | 0,776 ± 0,282 | 0,764 ± 0,245 |
| Attention U-Net | 0,914 ± 0,064 | 0,799 ± 0,263 | 0,772 ± 0,241 |
| U-Net++ | 0,914 ± 0,068 | 0,811 ± 0,247 | 0,765 ± 0,263 |

Les trois modèles sont proches (les écarts sont inférieurs à la variabilité entre patients). L'Attention U-Net offre le meilleur compromis entre performance et coût de calcul. Le tableau complet (IoU, précision, rappel, spécificité) est dans [`results/comparaison_modeles.csv`](results/comparaison_modeles.csv).

![Courbes d'entraînement](results/courbes.png)
![Matrices de confusion](results/matrices_confusion.png)
![Exemples de prédictions](results/predictions.png)

## Méthode

1. **Prétraitement** : normalisation z-score sur le cerveau, recadrage 160×160, 75 coupes axiales par patient (coupes 40 à 114), 3 masques binaires WT, TC, ET.
2. **Découpage par patient** : 259 / 55 / 55 patients (train / validation / test), sans fuite de données.
3. **Entraînement** : perte BCE + Dice, AdamW (1e-3), planning cosinus, 15 epochs, lots de 16, précision mixte, meilleur modèle sélectionné sur la validation.
4. **Évaluation** : Dice (cumulé et par patient), IoU, précision, rappel, spécificité, matrices de confusion.

## Structure du dépôt

```
.
├── notebooks/BraTS_3_architectures.ipynb   # code complet (Kaggle)
├── results/                                # tableau, courbes, matrices, prédictions
├── docs/
│   ├── rapport/rapport_BraTS.tex           # compte rendu LaTeX
│   └── schemas/                            # schémas explicatifs et carte mentale
├── requirements.txt
└── README.md
```

## Reproduire les résultats

Les données ne sont pas incluses dans ce dépôt (taille et licence).

1. Sur [Kaggle](https://www.kaggle.com), crée un notebook avec un GPU et ajoute le dataset `awsaf49/brats20-dataset-training-validation`.
2. Importe `notebooks/BraTS_3_architectures.ipynb` puis lance toutes les cellules.
3. Compte environ 2 h 20 sur un GPU T4 (prétraitement et entraînement des 3 modèles).

## Limites

Modèles 2D (pas de contexte 3D), 15 epochs seulement, un seul découpage et une seule graine, pas de test statistique. Les tumeurs atypiques restent mal segmentées (voir `results/predictions.png`).

## Auteure

Yasmine, Master Big Data et Systèmes Intelligents, FSDM Fès (Université Sidi Mohamed Ben Abdellah).

## Données

BraTS 2020 : Multimodal Brain Tumor Segmentation Challenge. Respecter la licence et les conditions d'utilisation du jeu de données.
