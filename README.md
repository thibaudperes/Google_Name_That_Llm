# Name That LLM — reconnaître quel LLM a écrit un texte

Classification d'auteur sur des textes générés : à partir d'un passage de quelques
dizaines à quelques centaines de mots, prédire lequel des **18 grands modèles de langage**
l'a écrit.

## Le problème

- **Données** : 2 699 passages étiquetés, écrits par 18 LLM en réponse à 150 prompts
  (chaque prompt a été posé à chacun des 18 modèles).
- **Tâche** : classification à 18 classes, sur le texte seul.
- **Métrique** : la **balanced accuracy**, c'est-à-dire la moyenne des rappels des 18 classes.
  Le hasard donne 1/18 ≈ 0,056.

Compétition Kaggle : [Name That LLM](https://www.kaggle.com/competitions/name-that-llm)

## Résultats

Balanced accuracy sur la validation groupée par prompt (540 textes, 30 prompts jamais vus
à l'entraînement). Source : [`results/metrics.json`](results/metrics.json).

**Résultat principal : 0,3537**, avec le mélange des probabilités de la meilleure baseline
TF-IDF (caractères + mots) et de distilgpt2 + LoRA, **poids LoRA = 0,25**. Le hasard
donne 0,056. C'est ce mélange qui produit la soumission.

| Modèle | Balanced accuracy |
|---|---|
| **Mélange retenu : meilleure baseline + LoRA, poids LoRA = 0,25** | **0,3537** |
| TF-IDF caractères + régression logistique | 0,2648 |
| TF-IDF caractères + mots, réglages par défaut (C = 1, caractères 2 à 4) | 0,2963 |
| TF-IDF caractères + mots, meilleurs réglages de la grille (C = 10, caractères 2 à 5) | 0,3148 |
| distilgpt2 + LoRA (tout le train, 5 epochs) | 0,2296 |

Score du mélange selon le poids donné à la LoRA (0 = meilleure baseline seule, 1 = LoRA seule) :

| Poids LoRA | 0 | 0,25 | 0,5 | 0,75 | 1 |
|---|---|---|---|---|---|
| Balanced accuracy | 0,3148 | **0,3537** | 0,3019 | 0,2556 | 0,2296 |

Le notebook choisit automatiquement le poids qui donne le meilleur score sur cette grille
(section 9b) : ici 0,25. Seule, la meilleure baseline bat la LoRA sur distilgpt2, mais
les deux se complètent. Avec un petit poids pour la LoRA, le mélange dépasse chacun
des deux modèles seuls (+0,039 sur la meilleure baseline). Avec un poids trop grand,
le score retombe.

### Grille sur la baseline caractères + mots

Balanced accuracy de validation pour chaque combinaison du réglage `C` de la régression
logistique et de la taille des n-grammes de caractères (les mots restent en 1 à 2) :

| C | caractères (2, 4) | caractères (2, 5) | caractères (3, 5) |
|---|---|---|---|
| 0,3 | 0,2519 | 0,2630 | 0,2704 |
| 1 | 0,2963 | 0,2926 | 0,2926 |
| 3 | 0,3093 | 0,3130 | 0,3037 |
| 10 | 0,3074 | **0,3148** | 0,3074 |

Le réglage `C` compte beaucoup plus que la taille des n-grammes : une régularisation
plus faible (C de 3 à 10) donne les meilleurs scores. La combinaison retenue
(C = 10, caractères 2 à 5) est choisie sur la validation.

### Matrices de confusion

Meilleure baseline : TF-IDF caractères + mots + régression logistique.

![Matrice de confusion de la baseline](figures/confusion_matrix_baseline.png)

distilgpt2 + LoRA :

![Matrice de confusion de la LoRA](figures/confusion_matrix.png)

Dans les deux cas, les erreurs ne sont pas réparties au hasard : la plupart restent
**à l'intérieur d'une même famille de modèles**. La baseline forme des blocs nets (les
modèles Gemini entre eux, les modèles GPT entre eux). La LoRA concentre davantage ses
réponses : la plupart des textes Gemini vont vers un seul modèle Gemini, la plupart des
textes GPT vers un seul modèle GPT, et certaines classes ne sont presque jamais prédites.
Les deux modèles reconnaissent en partie le fournisseur, beaucoup moins la version.

## Méthode

Le notebook [`notebooks/name_that_llm.ipynb`](notebooks/name_that_llm.ipynb) contient tout
le pipeline, avec une explication avant chaque cellule.

1. **Métrique écrite à la main** : la balanced accuracy, moyenne des rappels par classe,
   puis vérifiée avec `sklearn.metrics.balanced_accuracy_score`.
2. **Baselines : TF-IDF + régression logistique** (`make_pipeline`).
   - TF-IDF sur des n-grammes de **caractères** (2 à 4), pour garder la ponctuation et la
     typographie (tirets, apostrophes, points-virgules), qui révèlent beaucoup du style
     d'un modèle ;
   - TF-IDF **caractères + mots** : les n-grammes de caractères et les mots ou paires de
     mots (1 à 2) sont concaténés avec une `FeatureUnion`, devant la même régression
     logistique. Une petite grille (12 combinaisons) règle `C` et la taille des n-grammes
     de caractères.

   La meilleure des deux sur la validation est gardée pour le mélange et la soumission.
3. **Fine-tuning LoRA** : `distilgpt2` avec une tête de classification à 18 sorties
   (`AutoModelForSequenceClassification`), adapté avec LoRA via `peft`
   (r = 8, alpha = 16, sur les couches d'attention et du feed-forward). Seuls 0,73 % des
   poids sont entraînés (603 648 sur 82,5 millions). La boucle d'entraînement est écrite
   en PyTorch (AdamW, lr = 3e-4, lots de 16), sur tout le train (2 159 textes) pendant
   5 epochs, avec une graine fixée (`torch.manual_seed(42)`).
4. **Mélange** : moyenne pondérée des probabilités des deux modèles, évaluée pour
   les poids LoRA 0, 0,25, 0,5, 0,75 et 1. Le meilleur poids est retenu automatiquement
   (ici 0,25), puis utilisé pour la soumission.
5. **Analyse** : matrice de confusion, rappel par classe, paires de modèles les plus
   confondues.
6. **Soumission** : prédictions sur le test et écriture de `submission.parquet`
   (colonnes `id`, `model`).

## Validation groupée par prompt

Les 18 textes d'un même prompt traitent du même sujet, et **chaque modèle n'a écrit qu'un
seul texte par prompt**. Or le test de la compétition ne contient que des prompts
**absents** de l'entraînement. La validation utilise donc `GroupShuffleSplit` avec
`groups=prompt_id` : les 18 textes d'un prompt sont soit tous à l'entraînement, soit tous
en validation (30 prompts en validation, aucun prompt commun aux deux côtés).

Avec un découpage au hasard (`train_test_split` stratifié), les textes d'un même prompt se
retrouvent des deux côtés, et la mesure est faussée. Sur la meilleure baseline
(sections 4d et 4e du notebook) :

| Découpage | Balanced accuracy |
|---|---|
| Par prompt (comme le test) | 0,3148 |
| Au hasard | 0,1370 |
| Au hasard, en éliminant les modèles déjà vus pour ce prompt | 0,6667 |

Le hasard fait ici **baisser** le score, et ce n'est pas un bug. Le TF-IDF apprend le
vocabulaire du sujet d'un prompt en l'associant aux modèles dont le texte est à
l'entraînement. En validation, ce sujet pousse donc vers ces modèles-là, qui sont
justement les mauvaises réponses : 83,0 % des prédictions désignent un modèle dont le
texte pour ce même prompt est déjà à l'entraînement, donc une réponse impossible.
À l'inverse, il suffit d'éliminer ces modèles pour atteindre 0,6667. Cette information
(« qui a déjà répondu à ce prompt ») n'existe pas sur le test.

Dans un sens comme dans l'autre, un découpage au hasard mesure le sujet, pas le style.
Seul le découpage par prompt reproduit les conditions du test.

## Limites

- **Petit modèle** : distilgpt2 (82 millions de paramètres) est très petit pour distinguer
  18 LLM récents, dont plusieurs versions d'une même famille.
- **Matériel** : tout a été exécuté sur un MacBook Air M1 avec 8 Go de mémoire (backend `mps`).
- **Entraînement court** : 5 epochs seulement, avec des textes coupés à 256 tokens.
  Sur ce Mac, l'entraînement LoRA prend déjà environ 24 minutes. La perte de validation
  baissait encore à la dernière epoch : l'entraînement n'a pas totalement convergé.
- **Reproductibilité** : la graine est fixée (`torch.manual_seed(42)`), mais le backend
  `mps` ne garantit pas des calculs identiques d'une exécution à l'autre.
- **Une seule coupe de validation** (30 prompts) : les scores ont une incertitude non
  négligeable. Une validation croisée groupée (`GroupKFold`) serait plus fiable.
- **Poids du mélange choisi sur la validation** : le poids LoRA de 0,25 est celui qui
  donne le meilleur score sur la validation qui sert aussi à mesurer ce score. Le
  résultat principal (0,3537) est donc un peu optimiste. Sur des prompts nouveaux,
  il faut s'attendre à un score un peu plus bas.
- De même, les réglages de la grille et la baseline retenue sont choisis sur cette même
  validation : leurs meilleurs scores sont, eux aussi, un peu optimistes.

## Pistes

- Un modèle plus gros (0,5 à quelques milliards de paramètres) fine-tuné avec LoRA sur
  GPU (par exemple les GPU de Kaggle), sur tout le train, avec des textes plus longs.
  La section 11 du notebook liste les changements nécessaires (`target_modules`,
  `fan_in_fan_out`, chemins, précision `float16`).
- Une validation croisée groupée à 5 plis, pour des scores plus stables et des
  prédictions hors-pli utilisables pour un mélange.
- Des caractéristiques de style explicites (longueur, ponctuation, mise en forme)
  ajoutées à la baseline.

## Reproduire

**1. L'environnement**

```bash
conda env create -f environment.yml
conda activate name-that-llm
```

**2. Les données** : les télécharger depuis la
[page de la compétition](https://www.kaggle.com/competitions/name-that-llm/data)
(après acceptation du règlement), puis placer `train.csv`, `test.csv` et
`sample_submission.parquet` dans `data/raw/`. Ce dossier est ignoré par git :
les données de la compétition ne sont pas redistribuées ici.

**3. Le modèle** : le notebook fonctionne hors ligne (`HF_HUB_OFFLINE=1`). Il faut donc
télécharger `distilgpt2` une fois dans le cache Hugging Face :

```bash
python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification as M; AutoTokenizer.from_pretrained('distilgpt2'); M.from_pretrained('distilgpt2')"
```

**4. L'exécution**

```bash
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 notebooks/name_that_llm.ipynb
```

Le notebook régénère les deux figures de `figures/` et `results/metrics.json`. Sur un
MacBook Air M1 (8 Go), l'exécution complète a pris environ 28 minutes, dont environ
24 minutes pour l'entraînement LoRA et 2 minutes pour la grille de la baseline.

## Arborescence

```
name-that-llm/
├── notebooks/
│   └── name_that_llm.ipynb     # tout le pipeline, commenté cellule par cellule
├── figures/
│   ├── confusion_matrix.png             # matrice de confusion de la LoRA (validation)
│   └── confusion_matrix_baseline.png    # matrice de confusion de la meilleure baseline
├── results/
│   └── metrics.json            # scores de validation et réglages
├── data/
│   └── raw/                    # données Kaggle (non versionnées)
├── environment.yml
├── LICENSE
└── README.md
```

## Licence

Code sous licence [MIT](LICENSE). Les données appartiennent à la compétition Kaggle
et ne sont pas incluses dans ce dépôt.
