# Protocole du test indépendant (orthophotos des Pouilles)

Écrit le 3 décembre 2026, **avant toute étiquette et tout entraînement** sur ces images.
Toute modification ultérieure est ajoutée à la fin, avec sa date et sa raison.

## Question

Sur des zones jamais vues, un réseau siamois **pré-entraîné** repère-t-il mieux les oliviers secs ou disparus qu'un modèle classique
qui reçoit les mêmes images ? Le résultat est publié quel qu'il soit.

## Données

| Élément | Règle |
|---|---|
| Images | orthophotos régionales 2013 (0,5 m), 2016, 2019 et 2023 (0,2 m), RGB, WMS du SIT Puglia, compressées en JPEG par le serveur |
| Zones | 24 carrés de 1,6 km, choisis par règle fixe sans regarder les images : 6 bandes nord-sud, 4 zones par bande, à 10 km au moins d'OQDS et 7 km au moins les unes des autres |
| Biais connu | les zones sont prises là où des infections ont été déclarées : la fréquence des dégâts n'est pas celle de toute la région |
| Rôles | tirés au sort par bande (graine 2026) : 12 train, 6 validation, 6 test (`zones.csv`) |
| Arbres | couronnes isolées repérées sur l'image **2013** seulement, puis 100 arbres tirés au sort par zone |

Les images des zones de test ne sont pas affichées pendant la mise au point. Les annotateurs les voient, mélangées aux autres et sans nom de zone.

## Étiquettes

Trois personnes classent à l'œil l'état en 2016, 2019 et 2023 : verte, partielle, sèche, disparue, illisible. Aucun modèle ne propose de réponse.
10 % des arbres sont vus par deux personnes ; l'accord est mesuré par le kappa de Cohen. L'étiquette retenue est celle de l'annotateur principal.
Ce sont des états visibles, **pas un diagnostic de maladie**.

## Tâches

1. **Détection (principale).** Paires (2016, 2019), (2019, 2023) et (2016, 2023). L'arbre est vert ou partiel à la première date.
   Positif : sec ou disparu à la seconde.
2. **Anticipation (secondaire).** Entrées (2013, 2016) pour prédire 2019, et (2016, 2019) pour prédire 2023, parmi les arbres encore verts ou
   partiels à la dernière date d'entrée. Aucune image postérieure n'entre dans le modèle, le recalage ou la normalisation.

Les arbres « pas un olivier » et les dates illisibles sont retirés. Les effectifs retirés sont publiés.

## Modèles

| Famille | Modèles |
|---|---|
| Classique | régression logistique et gradient boosting, sur couleur, texture et différences ; avec et sans la même augmentation que les réseaux |
| Réseau de zéro | petit Siamese CNN |
| Réseaux pré-entraînés | Siamese sur ConvNeXt-Tiny (ImageNet) et sur ViT-S (DINOv2), affinés |

Mêmes vignettes, même recalage, mêmes paires pour tous. 3 graines, score = moyenne des graines. Réglages et arrêt choisis **sur la validation seulement**.

## Décision

- Mesure principale : AP (précision moyenne discrète) de la détection, toutes zones de test réunies.
- Sur la validation, on retient **un** modèle classique et **un** réseau. La comparaison principale est l'écart d'AP entre ces deux modèles.
- Intervalle à 95 % : bootstrap apparié, zones puis arbres, 2 000 tirages. Un écart dont l'intervalle contient zéro est déclaré **non démontré**.
- Mesures secondaires : AP par zone, rappel et précision en inspectant 5 % et 20 % des arbres, temps de calcul pour 1 000 arbres.
- Le test est ouvert **une seule fois**, par `pouilles_test.py`, qui refuse de tourner deux fois. Les autres modèles y sont affichés à titre descriptif.

## Limites connues d'avance

Aucun relevé de terrain. 6 zones de test seulement, donc des intervalles larges. Heures et saisons de prise de vue différentes.
Pouilles seulement : rien n'est démontré pour le Maroc. Licence de redistribution des images non confirmée : elles restent en local.

## Modifications

### 1. Étiquettes lues par une IA (03/12/2026 19:56, avant la première étiquette)

**Raison.** L'équipe n'a pas fait l'étiquetage humain prévu et a confié cette étape à l'assistant IA du projet (Claude Opus 5.5).

**Ce qui change**
- Les 2 400 arbres sont classés à l'œil par l'IA, sur des planches mélangées, sans zone, rôle ni score de modèle (`pouilles_etiquetage_ia.py`).
- Les 240 arbres prévus en double sont relus par la même IA. Cela mesure sa **constance**, pas un accord entre humains.
- L'IA voit les arbres de test au moment de les étiqueter. Le code des modèles et du test est donc figé avant (`gel_code.json`).

**Ce qui ne change pas** : zones, arbres tirés, tâches, modèles, choix sur la validation, mesure principale, ouverture unique du test.

**Conséquence.** Les scores mesurent l'accord avec une lecture d'image par IA. Ils ne valent ni une vérité humaine, ni un relevé de terrain.
Les pages d'étiquetage humain restent disponibles pour une vérification ultérieure.

### 2. Journal de la lecture (03/12/2026 20:07, avant tout entraînement et avant l'ouverture du test)

- **Erreur corrigée.** Les planches 67 à 72 ont d'abord été enregistrées avec 45 codes sur 144 différents des lectures notées devant les images.
  Les lectures d'origine ont été remises avant la fusion des étiquettes. Aucun modèle n'avait été entraîné.
- **Constance mesurée** (240 arbres relus) : même état dans 83,2 % des cas, kappa 0,80 pour « sec ou disparu ».
  Ce chiffre est sans doute **optimiste** : même lecteur, même séance, et certains arbres relus peu après la première lecture.
- Aucune étiquette n'est modifiée après cette date.
