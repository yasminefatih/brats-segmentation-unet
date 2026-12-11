# Segmentation de tumeurs cérébrales BraTS : U-Net, Attention U-Net et U-Net++

Projet de Master BDSI (FSDM Fès) : segmentation d'IRM cérébrales du jeu **BraTS 2020** et comparaison de **trois architectures** entraînées dans des conditions identiques.

## Objectif

Segmenter automatiquement trois sous-régions tumorales à partir de 4 modalités IRM (FLAIR, T1, T1ce, T2) :

| Région | Description |
|---|---|
| **WT** | Whole Tumor : toute la tumeur |
| **TC** | Tumor Core : le noyau tumoral |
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

## Schémas explicatifs

### 1. Prétraitement des données (vue simple)

![Prétraitement des données BraTS 2020](docs/schemas/schema_pretraitement_BraTS_vertical.png)

### 2. Prétraitement : pipeline détaillé et commenté

![Pipeline de prétraitement commenté](docs/schemas/pipeline_pretraitement_BraTS_commente.png)

### 3. Découpage par patient, Datasets et DataLoaders

![Split, Datasets et DataLoaders](docs/schemas/schema_split_dataloaders_BraTS.png)

### 4. Carte mentale du projet

![Carte mentale du projet](docs/schemas/carte_mentale_BraTS.png)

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
