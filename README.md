# Name That LLM – Reconnaître quel modèle de langage a écrit un texte

## Contexte

Posez la même question à 18 modèles de langage (LLM) : aucune réponse ne ressemble tout à
fait à une autre. Même dans un court paragraphe, chaque modèle laisse des indices dans son
choix de mots, son ton et la construction de ses phrases.

Savoir quel modèle a écrit un texte devient utile. De plus en plus de textes générés
circulent sur le web et dans les données d'entraînement. Identifier leur origine permet de
contrôler des données synthétiques, et de repérer un benchmark contaminé par des textes de
modèles.

Les détecteurs habituels se contentent de séparer un texte de machine d'un texte humain.
Retrouver le modèle exact est plus difficile : c'est ce qu'on appelle l'attribution
d'auteur. Chaque laboratoire laisse pourtant une empreinte de style, dans le vocabulaire,
les tournures et la ponctuation.

Ce projet s'appuie sur la compétition Kaggle
[Name That LLM](https://www.kaggle.com/competitions/name-that-llm).

## Objectif et évaluation

Pour chaque passage, il faut dire lequel des 18 modèles l'a écrit. On ne dispose que du
texte.

Les réponses sont notées avec la **balanced accuracy**. Pour chaque modèle, on calcule la
part de ses textes correctement attribués. Puis on fait la moyenne de ces 18 parts. Chaque
modèle compte donc autant, qu'il ait beaucoup ou peu de textes dans le test.

Une réponse au hasard donne 1 chance sur 18, soit 0,056.

## Données

### Les passages

Chaque passage est un paragraphe écrit par un LLM, en réponse à un prompt. Les prompts
couvrent la philosophie, la physique, les mathématiques, la biologie, l'informatique et
l'écriture créative. Les passages font entre 40 et 250 mots.

Les 18 modèles viennent de six laboratoires :

| Laboratoire | Nombre de modèles |
|---|---:|
| OpenAI | 5 |
| Anthropic | 5 |
| Google | 4 |
| ZAI | 2 |
| Qwen | 1 |
| Moonshot AI | 1 |

Plusieurs modèles sont des versions voisines d'une même famille, ce qui rend la tâche plus
difficile.

### Les fichiers

`train.csv` contient **2 699 passages**, écrits pour **150 prompts**. Chaque prompt a reçu
une réponse de chacun des 18 modèles, à une exception près.

| Colonne | Contenu |
|---|---|
| `id` | identifiant du passage |
| `prompt_id` | identifiant du prompt auquel le passage répond |
| `text` | le passage |
| `model` | le modèle qui l'a écrit, parmi les 18 |

`test.csv` contient environ **4 000 passages** à classer, avec seulement les colonnes `id`
et `text`. Ce jeu est caché : il n'est utilisé que lors d'une soumission sur Kaggle.

### Ce que précise l'énoncé

- **Les prompts du test sont absents de l'entraînement** : le modèle sera jugé sur des
  sujets qu'il n'a jamais vus.
- **La longueur des passages varie au hasard**, entre 40 et 250 mots : on ne peut compter
  ni sur la longueur, ni sur les mots du sujet.
- **Chaque laboratoire laisse une empreinte de style**, dans le vocabulaire, les tournures
  et la ponctuation.

Chacun de ces points a une conséquence sur la méthode :
- les prompts nouveaux imposent de valider sur des prompts jamais vus ;
- puisque le sujet n'aide pas, le modèle doit apprendre le style ;
- l'empreinte de ponctuation invite à regarder les textes caractère par caractère.

## Démarche

J'ai choisi de tout faire tourner sur mon ordinateur portable (MacBook Air M1, 8 Go de
mémoire). Cette contrainte guide plusieurs choix, en particulier la taille du modèle de
langage utilisé à l'étape 5.

### 1. Une validation sur des prompts jamais vus

Pour mesurer un modèle, je mets de côté une partie des passages d'entraînement. Le modèle
ne les voit pas, et je mesure son score dessus. C'est la validation.

Le test ne contient que des prompts nouveaux. Je mets donc de côté des prompts entiers :
30 prompts (540 passages) pour la validation, et 120 prompts (2 159 passages) pour
l'entraînement. Les 18 réponses à un même prompt sont toutes du même côté. Le découpage est
fait avec `GroupShuffleSplit`.

Tous les scores de la suite sont mesurés sur ces 540 passages.

### 2. Premier modèle : compter des morceaux de mots

L'énoncé dit que le style se voit dans le vocabulaire et la ponctuation. Je découpe donc
chaque texte en petites suites de 2 à 4 caractères. Ces suites gardent la ponctuation et la
typographie : tirets, apostrophes, points-virgules.

Chaque texte devient ensuite une liste de nombres avec la méthode TF-IDF. Une suite de
caractères compte beaucoup si elle revient souvent dans le texte et rarement dans les autres.

Sur ces nombres, j'entraîne une régression logistique. Pour chaque passage, elle donne une
probabilité pour chacun des 18 modèles.

Balanced accuracy : 0,2648. C'est près de 5 fois le hasard, avec un modèle très simple.

### 3. Ajouter les mots, puis régler le modèle

J'ajoute une deuxième description du texte : les mots, et les paires de mots qui se suivent.
Les deux descriptions sont mises côte à côte, devant la même régression logistique.

Balanced accuracy : 0,2963.

Deux réglages restent à choisir : la longueur des suites de caractères, et la force de la
régularisation (le paramètre `C`, qui règle à quel point le modèle peut coller aux données
d'entraînement). J'ai essayé 12 combinaisons, et gardé la meilleure.

Balanced accuracy : 0,3148.

### 4. Vérifier que la validation mesure bien le style

J'ai voulu voir ce que donnait un découpage au hasard, où les réponses à un même prompt se
retrouvent des deux côtés. Je m'attendais à un score trop beau. C'est l'inverse :

| Découpage | Balanced accuracy |
|---|---:|
| Par prompt (comme le test) | 0,3148 |
| Au hasard | 0,1370 |

L'explication tient en trois temps.

- Avec un découpage au hasard, le modèle a déjà vu le sujet de chaque passage de validation.
  Il le reconnaît à son vocabulaire.
- Il répond alors l'un des LLM qu'il a vus écrire sur ce sujet.
- Or chaque LLM n'a écrit qu'un seul texte par prompt. Ces LLM-là sont donc forcément de
  mauvaises réponses.

Résultat : 83 % des prédictions désignent un modèle qui ne peut pas être le bon. Le modèle
juge le sujet, pas le style.

Seul le découpage par prompt oblige le modèle à reconnaître une façon d'écrire.

### 5. Deuxième modèle : adapter un modèle de langage

Le premier modèle compte des morceaux de texte, sans rien comprendre aux phrases. J'ai donc
essayé une approche différente : partir d'un modèle de langage déjà entraîné à lire du
texte, et l'adapter à ma tâche.

J'utilise distilgpt2, un petit modèle de 82 millions de paramètres, qui tient dans la mémoire
de mon ordinateur. Je lui ajoute une sortie à 18 réponses, une par LLM.

Réentraîner tous ses paramètres serait lourd. J'utilise la méthode LoRA : le modèle
d'origine reste figé, et on entraîne seulement de petites matrices ajoutées à ses couches.
Seuls 0,73 % des paramètres sont entraînés (603 648 sur 82,5 millions).

L'entraînement porte sur les 2 159 passages, pendant 5 passes, et prend environ 24 minutes.

Balanced accuracy : 0,2296. C'est 4 fois le hasard, mais moins bien que le premier modèle.
Le modèle est petit, et les textes sont coupés à 256 tokens pour tenir en mémoire.

### 6. Combiner les deux modèles

Les deux modèles ne regardent pas la même chose. Le premier compte des caractères et des
mots, le second lit le texte comme une suite. Ils ne font donc pas les mêmes erreurs.

Je fais une moyenne pondérée de leurs probabilités, et j'essaie plusieurs poids pour le
modèle LoRA :

| Poids du modèle LoRA | 0 | 0,25 | 0,5 | 0,75 | 1 |
|---|---:|---:|---:|---:|---:|
| Balanced accuracy | 0,3148 | **0,3537** | 0,3019 | 0,2556 | 0,2296 |

Avec un poids de 0,25, le mélange fait mieux que chacun des deux modèles seul. Au-delà, le
score redescend : le modèle LoRA est utile comme second avis, pas comme avis principal.

### 7. Regarder les erreurs

Les erreurs ne sont pas réparties au hasard. La plupart restent à l'intérieur d'une même
famille : un texte d'un modèle Gemini est attribué à un autre modèle Gemini, un texte GPT à
un autre GPT.

Les deux modèles reconnaissent donc assez bien le laboratoire. Ils ont beaucoup plus de mal
à distinguer deux versions d'une même famille.

![Matrice de confusion du premier modèle](figures/confusion_matrix_baseline.png)

![Matrice de confusion du modèle LoRA](figures/confusion_matrix.png)

## Résultats

Balanced accuracy sur les 540 passages de validation
([`results/metrics.json`](results/metrics.json)).

| Modèle | Balanced accuracy |
|---|---:|
| Hasard (référence) | 0,056 |
| Caractères + régression logistique | 0,2648 |
| Caractères + mots | 0,2963 |
| Caractères + mots, réglés | 0,3148 |
| distilgpt2 + LoRA | 0,2296 |
| **Mélange des deux modèles** | **0,3537** |

Le mélange attribue correctement 35 % des textes de chaque modèle en moyenne, soit plus de
6 fois le hasard.

## Le notebook

Toute la démarche est détaillée dans
[`notebooks/name_that_llm.ipynb`](notebooks/name_that_llm.ipynb), avec le code et les
résultats de chaque étape. Il se lit directement sur GitHub, sans rien installer.

## Limites

- Le modèle de langage est petit. distilgpt2 est limité pour distinguer 18 LLM récents, dont
  plusieurs versions d'une même famille. Un modèle plus gros, entraîné sur GPU, ferait
  probablement mieux.
- L'entraînement est court. Après 5 passes, l'erreur de validation baissait encore.
- Je n'ai qu'un seul découpage de validation, sur 30 prompts. Les scores ont une part
  d'incertitude.
- Les réglages et le poids du mélange sont choisis sur cette même validation. Le score final
  est donc un peu optimiste.
- Les scores sont ceux de ma validation. Les données appartiennent à Kaggle et ne sont pas
  incluses dans ce dépôt.
