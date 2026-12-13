# Project-JEE-DL — OliveSmart OLV-6

**Objectif : repérer les couronnes d'olivier qui disparaissent**, sur des images satellitaires WorldView-2 de 2019, 2020 et 2021
(jeu OQDS, Pouilles, Italie, 0,5 m par pixel), pour **choisir quels arbres inspecter en premier**.

Deux questions à ne pas confondre :
- **détecter** une couronne déjà disparue : ça fonctionne, avec une précision modeste ;
- **anticiper** une disparition un an avant : résultat faible, piste exploratoire.

| Tâche | Entrée | Sortie | Modèle |
|---|---|---|---|
| Suivi temporel | 3 dates par arbre | état de la couronne à chaque date | CNN + GRU (3 graines) |
| Tâche A | 2 dates par arbre | disparition de la couronne (oui / non) | Siamese CNN v2 (utilisé dans l'application) |
| Tâche B | photo de drone | boîte autour de chaque couronne | YOLO11n |

**Vocabulaire.** Les étiquettes sont des proxys lus sur les images, **pas un diagnostic de maladie**. Dans le code et les fichiers :

| Nom court | Sens |
|---|---|
| `sain` | couronne présente |
| `dépérissant` | couronne présente, mais disparue à la date suivante |
| `mort` | couronne disparue (mort, arrachage ou autre cause) |

## Résultats à retenir : régions jamais vues

5 régions séparées par un **tampon de 50 m**. Chaque région est testée par des modèles entraînés sans elle. 71 586 arbres, 2 037 disparitions.

| Détection de la disparition en 2021 | AP moyenne | Min – max par région | Trouvées en inspectant 5 % des arbres |
|---|---|---|---|
| Régression logistique (texture, 2021 recalée) * | 0,41 | 0,14 – 0,62 | 55 % |
| Siamese combiné (contrastive, recalage, augmentation d'éclairage) * | 0,38 | 0,13 – 0,81 | 49 % |
| Siamese v2, BCE + contrastive | 0,33 | 0,14 – 0,56 | 51 % |
| CNN + GRU | 0,29 | 0,11 – 0,58 | 42 % |
| **Siamese v2 (référence)** | **0,26** | 0,13 – 0,49 | 44 % |
| Hasard | 0,03 | | 5 % |

\* Variantes ajoutées après lecture des premiers résultats : exploratoires.

- Sur OQDS, un réseau appris de zéro **ne dépasse pas** une régression logistique nourrie avec la texture des mêmes images.
- L'**anticipation** (2019 et 2020 seulement) a une AP de 0,06 à 0,09, pour un hasard de 0,025.
- La supériorité de la mémoire temporelle (GRU, LSTM) n'est pas démontrée.

## Test indépendant : autres lieux, autres images (orthophotos à 0,2 m)

> ⚠️ **Les étiquettes ont été lues par une IA** (Claude Opus 5.5), pas par des humains : l'étiquetage humain prévu n'a pas été fait. Les scores mesurent l'accord avec cette lecture, sans relevé de terrain.

24 zones des Pouilles (12 entraînement, 6 validation, 6 test), 2 069 arbres gardés. Règles et code figés avant la première étiquette, un réseau et un modèle classique choisis sur la validation, test ouvert **une seule fois**.

| Tâche | Réseau pré-entraîné (Siamese DINOv2) | Modèle classique | Écart d'AP [IC 95 %] | Conclusion |
|---|---|---|---|---|
| **Détection** : arbre sec ou disparu à la 2e date (hasard 0,281) | **0,892** | 0,832 (régression logistique) | +0,059 [0,007 ; 0,090] | **réseau meilleur** |
| **Anticipation** : sec ou disparu 3 ou 4 ans plus tard (hasard 0,219) | 0,545 | 0,492 (boosting) | +0,053 [-0,059 ; 0,120] | écart **non démontré** |

- Le gain semble venir du **pré-entraînement** : un petit Siamese appris de zéro fait 0,833, comme la régression logistique.
- Gain pratique petit : en inspectant 20 % des paires, 233 cas trouvés contre 228.
- Ces AP ne se comparent pas à celles d'OQDS : 28 % de positifs ici, 3 % là-bas.

Détail : `outputs/pouilles/` et §6.15 du notebook.

## Résultats sur la partition d'origine (optimistes)

Ce Test a été consulté plusieurs fois et certains de ses arbres sont à 1,6 m d'arbres d'entraînement. Ici, seul le **Siamese initial** (phase 1, Test ouvert une fois)
est un résultat confirmatoire.

| Modèle | AP [IC 95 %] |
|---|---|
| CNN + GRU, entraînement prolongé (10 142 arbres) | 0,657 [0,15 ; 0,82] |
| CNN seul, sans mémoire (10 142 arbres) | 0,409 [0,04 ; 0,61] |
| Siamese v2, 5 graines (10 205 arbres) | 0,486 [0,11 ; 0,73] |
| **Siamese CNN initial** (10 205 arbres, confirmatoire) | **0,220** [0,03 ; 0,44] |
| TCN sur intensités (10 205 arbres) | 0,062 [0,01 ; 0,15] |

| Tâche B (679 couronnes, drone, Maroc) | mAP50 | F1 | Temps par tuile (CPU) |
|---|---|---|---|
| **YOLO11n** | 0,839 | 0,823 | 35 ms |
| Faster R-CNN | 0,856 | 0,844 | 176 ms |

**Limites** : une seule région italienne, étiquettes lues à l'œil sur les images (par une IA pour le test indépendant), aucun relevé de terrain. Le transfert au Maroc est une hypothèse à vérifier.
Une relecture humaine des étiquettes du test indépendant reste nécessaire.

**Usage d'IA** : un assistant (Claude) a aidé à écrire le code et les documents, et a lu les étiquettes du test indépendant.

## Arborescence

```
Project-JEE_DL/
├── README.md                          ce fichier
├── README_DEMARRAGE.md                installation et téléchargement des données
├── requirements.txt                   bibliothèques Python
├── OLV6_Notebook_Cours.ipynb          ★ notebook principal, à lire en premier
├── OLV6_Comparaison_Complete.ipynb    premier notebook (5 méthodes, tâche A)
├── scripts/                           code : données, entraînement, évaluation, inférence
├── services/                          application web (Spring Boot + FastAPI)
├── outputs/                           résultats, figures et modèles entraînés
├── data/                              (local) données brutes et préparées, environ 5,8 Go
├── donnees_maroc/                     (local) images marocaines de test
└── *.docx, *.pdf                      (local) rapports et explications
```

« (local) » : non envoyé sur GitHub (voir `.gitignore`).

### Notebooks

| Fichier | À quoi il sert |
|---|---|
| `OLV6_Notebook_Cours.ipynb` | Tout le projet selon les étapes du cours, déjà exécuté. La **partie 6** traite le suivi temporel ; le **§6.14**, la validation sur régions séparées ; le **§6.15**, le test indépendant (à lire en priorité). |
| `OLV6_Comparaison_Complete.ipynb` | Première version : audit des données et comparaison de 5 méthodes (seuil, CUSUM, Isolation Forest, TCN, Siamese). |

### `scripts/`

**Validation sur régions séparées** (réponse aux remarques du professeur)

| Fichier | À quoi il sert |
|---|---|
| `validation_regionale.py` | Fige le protocole (5 régions, tampon de 50 m), entraîne les réseaux et les modèles classiques. |
| `validation_regionale_eval.py` | Scores par région, comparaisons, robustesse à l'éclairage, recalage. |
| `validation_regionale_figures.py` | Dessine les figures `regions_ap` (rapport et notebook) et `robustesse_eclairage` (notebook). |
| `validation_application.py` | Explique les écarts d'effectifs et teste l'application sur des régions jamais vues. |

**Test indépendant dans les Pouilles** (terminé, étiquettes lues par une IA)

| Fichier | À quoi il sert |
|---|---|
| `pouilles_telechargement.py` | Choisit les 24 zones par une règle fixe et télécharge les orthophotos 2013, 2016, 2019 et 2023 ; télécharge aussi la zone OQDS. |
| `pouilles_arbres.py` | Repère les couronnes sur 2013 et tire 100 arbres par zone. |
| `pouilles_etiquetage_ia.py` | **Utilisé.** Crée les planches mélangées lues par l'IA, puis réunit ses lectures et mesure sa constance. |
| `pouilles_etiquetage.py` | Pages d'étiquetage pour 3 personnes. **Non utilisé pour l'instant**, prêt pour une relecture humaine. |
| `pouilles_modeles.py` | Entraîne les modèles classiques, le petit Siamese et les Siamese pré-entraînés ; choisit sur la validation. |
| `pouilles_test.py` | Ouvre le test une seule fois. |
| `audit_oqds.py` | Prépare le contrôle humain de 240 étiquettes OQDS sur les orthophotos 2019 et 2023. **Contrôle pas encore fait.** |

**Suivi temporel**

| Fichier | À quoi il sert |
|---|---|
| `deperissement_temporel.py` | Étiquettes par date, entraînement LSTM / GRU / TCN / CNN, évaluation, Grad-CAM. |

**Tâche A : disparition d'arbres**

| Fichier | À quoi il sert |
|---|---|
| `audit_datasets.py` | Audit des quatre sources de données brutes. |
| `prepare_oqds.py` | Prépare OQDS : contrôle qualité, patches, découpage spatial. |
| `train_evaluate.py` | Entraîne et évalue les 5 méthodes de départ. |
| `train_improved.py` | Entraîne le Siamese v2. |
| `experiments_ablation.py` | Ablation : 1, 2 ou 3 dates, couleur, partage des poids. |
| `experiments_spatial.py` | Fuite spatiale, validation croisée, robustesse. |
| `experiments_regions.py` | Test sur des régions entières jamais vues. |
| `experiments_fiche.py` | Expériences demandées par la fiche du projet. |
| `analyses_remarques.py`, `analyses_complementaires.py` | Analyses faites en réponse aux remarques du jury. |
| `analyze_black_pixels.py` | Effet des pixels noirs sur les résultats. |
| `complementary_report.py` | Expériences complémentaires et leur synthèse. |
| `benchmark_compute.py` | Temps de calcul comparés. |
| `comparaison_finale_oqds.py` | Comparaison finale de tous les modèles de la tâche A. |

**Tâche B : détection de couronnes**

| Fichier | À quoi il sert |
|---|---|
| `couronnes_donnees.py` | Audit des annotations et découpage sans fuite. |
| `couronnes_entrainement.py` | Entraîne et compare YOLO11n et Faster R-CNN. |
| `couronnes_inference.py` | Détecte les couronnes sur une image (utilisé par l'API). |

**Décalage entre les images et prétraitement**

| Fichier | À quoi il sert |
|---|---|
| `audit_recalage_oqds.py` | Mesure le décalage entre 2019, 2020 et 2021 (3 à 11 m pour 2021). |
| `recalage.py` | Fonctions de recalage entre deux dates. |
| `recalage_oqds_experimental.py` | Étudie si une correction du décalage est possible. |
| `experience_phase27.py` | Compare le Siamese avec et sans correction. |
| `experiences_phase2.py` | Expériences de prétraitement. |
| `olv6_pretraitement.py` | Prétraitement des images satellite et drone. |
| `olv6_coordonnees.py` | Précision des coordonnées des arbres. |
| `olv6_multisource.py` | Reconnaît le type d'image et refuse celles qui ne conviennent pas. |

**Utilisation sur une nouvelle zone**

| Fichier | À quoi il sert |
|---|---|
| `olv6_inference.py` | Cœur de l'inférence du Siamese v2 (partagé avec l'API). |
| `inferer_nouvelle_zone.py` | Produit les alertes à partir de deux images et d'une liste d'arbres. |
| `carte_et_garde_fous.py` | Carte des alertes et seuils de sécurité. |
| `export_onnx_memoire.py` | Exporte le Siamese v2 en ONNX et mesure la mémoire. |
| `protocole_terrain.py` | Prépare les visites de terrain et calcule les indicateurs. |
| `collecte_images_maroc.py`, `audit_images_maroc.py` | Recherche et audit d'images marocaines. |

**Génération de documents et contrôles**

| Fichier | À quoi il sert |
|---|---|
| `build_notebook_cours.py` | Construit `OLV6_Notebook_Cours.ipynb`. |
| `build_notebook.py` | Construit `OLV6_Comparaison_Complete.ipynb`. |
| `build_pdf_report.py`, `build_report_remarques.py` | Génèrent d'anciens rapports PDF. |
| `dossier_dl_finale.py` | Rassemble les résultats dans `outputs/deep_learning_final/`. |
| `verification_dl_finale.py`, `validate_outputs.py`, `check_reproducibility.py` | Vérifient les résultats et la reproductibilité. |

### `outputs/`

| Dossier | Contenu |
|---|---|
| `validation_regionale/` | **Résultats à citer en premier.** `protocole.json` et `partitions_*.csv` (figés), `resultats/` (tableaux, prédictions par arbre), `modeles/`, `figures/`, `application/` (preuves REST, GeoJSON). |
| `pouilles/` | Test indépendant. `PROTOCOLE.md` (règles et modifications datées), `gel_code.json` (empreintes du code figé), `zones.csv`, `arbres_*.csv`, `manifeste_*.csv` (images), `lectures_ia.txt`, `etiquettes.csv` et `etiquetage_bilan.json` (étiquettes de l'IA), `validation.csv` et `choix_fige.json` (choix avant le test), `test_ouvert.json` (verrou), `test_resultats.csv`, `test_par_zone.csv`, `test_scores.csv` et `test_comparaison.json` (résultats), `audit_oqds/` (tirage du contrôle OQDS). |
| `LISTE_CONTROLE.md` | Chaque demande de la fiche et du professeur, avec son état et sa preuve. |
| `deperissement/` | Suivi temporel : scores, prédictions, Grad-CAM. `modeles/` = entraînement initial, `modeles_max/` = entraînement prolongé (contient le CNN + GRU retenu). |
| `runs/improved_v1/` | **Siamese v2 retenu** : modèles, scores, ablation, ONNX. |
| `runs/max_v1/` | Siamese v2 avec entraînement prolongé (non retenu). |
| `detection_couronnes/` | YOLO11n et Faster R-CNN : partitions, modèles, résultats. |
| `entrainement_max/` | Script qui lance tous les entraînements prolongés. |
| `models/`, `results/`, `figures/` | Modèles, scores et figures des 5 méthodes de départ. |
| `comparaison_finale_oqds/` | Comparaison finale des modèles de la tâche A. |
| `audit_recalage_oqds/`, `recalage_oqds_experimental/` | Mesure du décalage entre images et essais de correction. |
| `architecture_multisource/` | Contrôle du type d'image en entrée. |
| `deep_learning_final/` | Fiches des modèles, limites et guide de reproduction. |
| `audit_entrainement_global/` | Inventaire des données, des modèles et des entraînements. |
| `integration_yolo/`, `olivesmart_demo/` | Essais de l'application de bout en bout. |

### `services/`

| Élément | À quoi il sert |
|---|---|
| `backend-springboot/` | Application Java : exploitations, parcelles, oliviers, analyses, interface web. |
| `inference_api/` | API Python (FastAPI) qui exécute les modèles ONNX, avec ses tests. |
| `demo/` | Scripts de démonstration. |
| `docker-compose.yml` | Base PostgreSQL pour le développement (mot de passe d'exemple, à changer en production). |
| `README.md` | Démarrage et fonctionnement détaillés. |

**Connexion** : compte `lecteur` (consultation) et compte `agronome` (analyses et décisions). Mots de passe dans `OLIVESMART_MDP_LECTEUR` et
`OLIVESMART_MDP_AGRONOME`, sinon tirés au hasard et affichés au démarrage.
**Inspections** : une alerte n'est définitive qu'après la décision d'un agronome ; l'historique est gardé par arbre.

L'application utilise le Siamese v2 et YOLO11n. Le CNN + GRU et le Siamese DINOv2 du test indépendant n'y sont pas intégrés.
Si un lot est suspendu ou mis de côté par les garde-fous, il faut une **vérification humaine** : sur la région la plus touchée, ils écartent de vraies disparitions.

### Documents PDF et Word (gardés en local, non envoyés sur GitHub)

| Fichier | À quoi il sert | État |
|---|---|---|
| `outputs/rapport_v3/OLV6_Rapport_6p.pdf` | **Rapport final à rendre** (6 pages), avec la validation sur régions séparées et le test indépendant. Source : `OLV6_Rapport_6p.tex`. | ✅ à jour |
| `outputs/rapport_v3/OLV6_Rapport_15p.pdf` | **Rapport Deep Learning** (15 pages, une colonne), sans la partie application. Il répond point par point aux remarques du professeur (section 2) et ajoute les tableaux par région, les tableaux et figures retirés du 6 pages et deux figures du test indépendant. Aperçu compilé localement. | ✅ à jour |
| `outputs/rapport_v3/OLV6_Rapport_15p_overleaf/` | Source du rapport de 15 pages pour Overleaf : `main.tex` et `figures/` (8 images). Aucune image des Pouilles. L'ancienne version avec l'application est archivée dans `ancien/OLV6_Rapport_15p_avec_application.tex`. | ✅ à jour |
| `outputs/rapport_v3/OLV6_Article_2colonnes/` | Même rapport au format article (deux colonnes, 13 pages) pour Overleaf : `main.tex` et `figures/` (8 images). PDF : `OLV6_Article_2colonnes.pdf` ; zip : `OLV6_Article_2colonnes_overleaf.zip`. | ✅ à jour |
| `outputs/rapport_v3/OLV6_Rapport_15p_overleaf.zip` | Le même dossier en zip, à importer sur Overleaf (*New Project → Upload Project*). | ✅ à jour |
| `OLV6_Explication_Notebook_v6.docx` | Explique le notebook cellule par cellule, prépare les questions et **répond point par point aux remarques du professeur** (section 8). | ✅ à jour |
| `outputs/rapport_v3/OLV6_Rapport_v3.pdf` | Rapport long (10 pages) sur la tâche A. | ancien, sans l'objectif principal |
| `outputs/rapport_v3/ancien/OLV6_Rapport_6p_23nov.pdf`, `_02dec.pdf`, `_03dec_avant_test.pdf` | Versions du 23 novembre, du 2 décembre et du 3 décembre (avant le test indépendant) du rapport de 6 pages. | archive |
| `outputs/OLV6_Rapport_Actualise_Siamese_v2.pdf` | Rapport de 23 pages après l'arrivée du Siamese v2. | archive |
| `outputs/OLV6_Rapport_Final_8_Pages.pdf` | Premier rapport (8 pages, 5 méthodes). | archive |
| `outputs/OLV6_Reponses_Remarques.pdf` | Réponses aux remarques du jury, point par point. | archive |
| `outputs/Revue_scientifique_OliveSmart.pdf` | Relecture scientifique du manuscrit et corrections proposées. | archive |
| `OLV6_Explication_Notebook.docx`, `_v2` à `_v5` | Anciennes versions de l'explication du notebook. | archive |

### Fichiers non versionnés

- **Données** (`data/`, `donnees_maroc/`) : à télécharger, voir `README_DEMARRAGE.md`.
- **Modèles du test indépendant** (`data/nouvelles_donnees/pouilles_modeles/`) : à recréer avec `pouilles_modeles.py`.
- **Poids de Faster R-CNN** (74 à 148 Mo) : à recréer avec `couronnes_entrainement.py`.
- **Images et inventaires marocains** (`outputs/validation_maroc/`) : droits d'usage à vérifier.

### Sources des nouvelles données

| Source | Usage | Licence |
|---|---|---|
| Orthophotos des Pouilles 2013, 2016, 2019, 2023 (WMS du SIT Puglia) | test indépendant | **non confirmée** : images gardées en local, jamais redistribuées |
| Points d'infection Xylella, E. Raparelli et S. Bajocco, 2023, [doi:10.6084/m9.figshare.22220872.v2](https://doi.org/10.6084/m9.figshare.22220872.v2) | choix des 24 zones | CC BY 4.0 |
| Couronnes du Harz (Allemagne) | téléchargées, pas encore utilisées | CC BY 4.0 |
| Poids ConvNeXt-Tiny (ImageNet) et ViT-S DINOv2, via `timm` | Siamese pré-entraînés | Apache 2.0 |

## Installation
Voir `README_DEMARRAGE.md`, puis `pip install -r requirements.txt`.

## Reproduire la validation sur régions séparées
Mêmes prérequis que ci-dessous, plus `recalage_oqds_experimental.py` (patches 2021 recalés). Un GPU est conseillé : environ 3 s par époque, contre 100 s sur CPU.
```
python scripts/validation_regionale.py protocole
python scripts/validation_regionale.py entrainer
python scripts/validation_regionale.py classique
python scripts/validation_regionale.py classique_aug
python scripts/validation_regionale_eval.py scores
python scripts/validation_regionale_eval.py robustesse
python scripts/validation_regionale_eval.py recalage
python scripts/validation_regionale_figures.py
```
Versions utilisées : Python 3.12, PyTorch 2.15 (CUDA 13.2, RTX 4060), scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.1.1, rasterio 1.5.2, ONNX Runtime 1.32, timm 1.0.31 (test indépendant seulement).

## Reproduire le test indépendant des Pouilles
Ne pas relancer `zones` ni `tirer` : les zones et les arbres sont figés.
```
python scripts/pouilles_telechargement.py images
python scripts/pouilles_etiquetage_ia.py planches  # lectures de l'IA dans outputs/pouilles/lectures_ia.txt
python scripts/pouilles_etiquetage_ia.py fusionner
python scripts/pouilles_modeles.py preparer
python scripts/pouilles_modeles.py classique
python scripts/pouilles_modeles.py reseaux
python scripts/pouilles_modeles.py choisir
python scripts/pouilles_test.py                    # une seule fois
```
`choisir` et `pouilles_test.py` refusent de tourner une seconde fois : `choix_fige.json` et `test_ouvert.json` existent déjà. C'est voulu. Il faut un GPU et la bibliothèque `timm`.

## Reproduire le suivi temporel
Prérequis, dans l'ordre : `prepare_oqds.py` (données OQDS), `train_improved.py` (patches 32×32 de 2019 et 2021, normalisation), puis
`experiments_ablation.py` (patches de 2020).
```
python scripts/deperissement_temporel.py audit
python scripts/deperissement_temporel.py baselines
python scripts/deperissement_temporel.py train --arch gru --seed 0 --epochs 40 --patience 12 --sched cosine --dossier modeles_max
python scripts/deperissement_temporel.py evaluer --dossier modeles_max
```
Répéter `train` pour `lstm`, `gru`, `tcn`, `cnn` et les graines 0, 1, 2 avant `evaluer`.

## Utiliser le Siamese v2 sur une nouvelle zone (par exemple au Maroc)
Prérequis : les 5 modèles ONNX (`scripts/export_onnx_memoire.py`) et les seuils des garde-fous
(`scripts/carte_et_garde_fous.py`), déjà présents dans `outputs/runs/improved_v1/experiments/`.

1. **Alertes** : deux images RGB (GeoTIFF, n'importe quel CRS projeté et résolution, rééchantillonnées à 0,5 m)
   et les arbres (GeoJSON, GPKG, SHP ou CSV x, y).
   ```
   python scripts/inferer_nouvelle_zone.py --avant 2023.tif --apres 2025.tif --arbres arbres.geojson --sortie sorties/zone1
   ```
   Sorties : `alertes.geojson` (WGS84), `alertes.csv`, `resume.json`. Décisions : `alerte_forte`, `alerte_a_verifier`,
   `pas_d_alerte`, `image_non_exploitable` (G1), `bloc_atypique` (G2), `recalage_douteux` (G5), `lot_suspendu` (G4 ;
   la décision du modèle reste dans `decision_hors_G4`). `--corriger-recalage` recale les patches au lieu de les signaler.
2. **Liste d'inspection** : toutes les alertes dans un budget de 2 % des arbres, plus un contrôle de 5 % tiré parmi
   les non-alertes (davantage près du seuil), chacun avec son poids d'échantillonnage.
   ```
   python scripts/protocole_terrain.py preparer --alertes sorties/zone1/alertes.csv --sortie sorties/zone1/terrain
   ```
   Sur le terrain, remplir `statut` (codes dans `codes_statut.json` : `present_sain`, `present_stresse`, `deperissant`,
   `mort_sur_pied`, `arrache`, `absent_autre`, `non_vu`), `cause_probable`, `photo`, `commentaire`.
3. **Indicateurs** : précision des alertes, rappel et PR-AUC estimés (pondérés), IC95 par bootstrap des blocs,
   part de chaque statut signalée par une alerte, visites par vrai positif.
   ```
   python scripts/protocole_terrain.py evaluer --liste liste_remplie.csv --sortie sorties/zone1/terrain
   python scripts/protocole_terrain.py evaluer --liste liste_remplie.csv --sortie ... --positif deperissant,mort_sur_pied
   ```
   Prévoir au moins une vingtaine de blocs de 250 m pour des intervalles de confiance exploitables.

## Auteurs
NAZIH Salma, GARTITE Yassine, TECHA Abderrahmane — 5IIR, 2026–2027.
