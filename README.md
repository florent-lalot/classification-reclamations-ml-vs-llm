# Projet 12 – Comparez des algorithmes d'IA entre Machine Learning et LLM

Projet de la formation **Développeur IA** (OpenClassrooms).

## Contexte

ZenAssist, éditeur d'une plateforme SaaS de suivi de réclamations clients, souhaite **étiqueter automatiquement** chaque réclamation par produit afin de la router vers le bon service de support.

Ce projet compare deux approches et aboutit à une recommandation :

- **LLM** : un modèle de langage (Mistral) prédit le produit à partir d'un prompt ;
- **Machine Learning** : des modèles de classification entraînés sur les réclamations étiquetées.

Les deux approches sont évaluées sur **les mêmes données de test**, avec **les mêmes métriques** : F1 macro (principale), accuracy, F1 pondéré, matrice de confusion, temps de réponse et coût.

## Structure du projet

```
.
├── Mission 1 Explorez deux algorithmes de classification/
│   ├── 01_exploration.ipynb                                        # Étape 1 : analyse et préparation des données
│   └── 02_evaluation_llm.ipynb                                     # Étape 2 : évaluation de l'approche LLM
├── Mission 2 Mettez en place l'approche par LLM/                   # Mise en place de l'approche LLM
├── Mission 3 Mettez en place l'approche par Machine Learning       # Mise en place de l'approche Machine Learning
├── metriques.py                                                    # Fonction d'évaluation commune aux deux approches
├── train_sample.csv                                                # 20 réclamations du train pour itérer sur le prompt
├── test_sample.csv                                                 # 1 000 réclamations du test pour l'évaluation du LLM
├── .gitignore
└── README.md
```

## Données

Le fichier `dataset.csv` (≈ 609 Mo) n'est pas versionné sur GitHub.

1. Le télécharger : **(https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/2464_D%C3%A9veloppeur_IA/P12/dataset.csv)**
2. Le placer **à la racine du projet**.

Les fichiers `train.csv` et `test.csv` ne sont pas versionnés non plus : ils sont générés par `01_exploration.ipynb`.

### Préparation des données (étape 1)

| Étape                                                          | Résultat                            |
| -------------------------------------------------------------- | ----------------------------------- |
| Dataset d'origine                                              | 1 282 355 réclamations, 15 colonnes |
| Réclamations avec texte (`Consumer Claim`)                     | 383 564                             |
| Regroupement des catégories qui se recoupent                   | 18 → 11 classes                     |
| Suppression de la classe fourre-tout `Other financial service` | 10 classes                          |
| Suppression des textes contradictoires et des doublons         | 366 507 réclamations                |
| Split 80/20 stratifié (`random_state=42`)                      | train 293 205 / test 73 302         |

- **Entrée (X)** : `Consumer Claim`, le texte de la réclamation
- **Cible (y)** : le produit concerné (`Tag`, après regroupement)

## Métriques

Définies dans `metriques.py` (fonction `evaluer`) :

- **F1 macro** : métrique principale, chaque classe pèse autant, ce qui est important avec des classes déséquilibrées ;
- accuracy et F1 pondéré, en complément ;
- temps de réponse moyen par réclamation (ms) ;
- coût estimé pour l'approche LLM.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install pandas matplotlib scikit-learn ipykernel mistralai python-dotenv
```

Créer un fichier `.env` à la racine (jamais versionné) :

```
MISTRAL_API_KEY=votre_clé
```

## Utilisation

1. Exécuter `01_exploration.ipynb` : il génère `train.csv`, `test.csv`, `train_sample.csv` et `test_sample.csv`.
2. Exécuter `02_evaluation_llm.ipynb` pour l'évaluation du LLM.
3. Les missions suivantes réutilisent les mêmes fichiers de données et `metriques.py`.

## Résultats

_À compléter à la fin de la mission : tableau comparatif LLM vs Machine Learning (F1 macro, accuracy, temps de réponse, coût) et recommandation finale._

## Avancement

- [x] Mission 1, étape 1 : analyse exploratoire et préparation des données
- [ ] Mission 1, étape 2 : évaluation de l'approche LLM
- [ ] Mission 1, étape 3 : évaluation de l'approche Machine Learning
- [ ] Mission 1, livrable : diaporama et recommandation
- [ ] Mission 2 : mise en place de l'approche LLM
- [ ] Mission 3 : mise en place de l'approche Machine Learning
