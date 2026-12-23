# Projet 12 – Comparez des algorithmes d'IA entre Machine Learning et LLM

Projet de la formation **Développeur IA** (OpenClassrooms).

## Contexte

ZenAssist, éditeur d'une plateforme SaaS de suivi de réclamations clients, veut **étiqueter automatiquement** chaque réclamation par produit pour la router vers le bon service.

Deux approches sont comparées, sur **les mêmes données de test** et avec **les mêmes métriques** :

- **LLM** : Mistral prédit le produit à partir d'un prompt ;
- **Machine Learning** : un modèle entraîné sur les réclamations étiquetées.

## Structure du projet

```
.
├── Notebooks et présentation/
│   ├── 01_exploration.ipynb         # Analyse et préparation des données
│   ├── 02_evaluation_llm.ipynb      # Évaluation de l'approche LLM
│   ├── 03_evaluation_ml.ipynb       # Évaluation de l'approche Machine Learning
│   └── Presentation_ZenAssist.pptx  # Diaporama pour le client
├── metriques.py                     # Fonction d'évaluation commune
├── requirements.txt                 # Dépendances Python
├── train_sample.csv                 # 20 réclamations pour régler le prompt
├── test_sample.csv                  # 1 000 réclamations de test (LLM et ML)
├── .gitignore
└── README.md
```

Ce dépôt contient la **Mission 1** (exploration et comparaison). Les Missions 2 et 3 sont dans l'autre dépôt [dev-ia-P12](https://github.com/florent-lalot/dev-ia-P12) : l'application ZenAssist (dossier `javascript/`) et le service Python de Machine Learning (dossier `ml-service/`).

## Données

`dataset.csv` (≈ 609 Mo) n'est pas versionné :

1. Le télécharger : **[dataset.csv](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/2464_D%C3%A9veloppeur_IA/P12/dataset.csv)**
2. Le placer à la racine du projet.

`train.csv`, `test.csv` et les fichiers `resultats_llm_*.csv` ne sont pas versionnés : ils sont générés par les notebooks.

**Préparation :** 1 282 355 réclamations au départ, 383 564 avec texte. Après regroupement des catégories proches (18 → 10), suppression de la classe fourre-tout `Other financial service`, des doublons et des textes contradictoires : **366 507 réclamations**, séparées en train 293 205 / test 73 302 (80/20 stratifié, `random_state=42`).

## Métriques

Définies dans `metriques.py` : **F1 macro** (principale, chaque classe compte autant), accuracy, F1 pondéré, temps de réponse par réclamation et coût. Un F1 macro hors `Consumer Loan` est aussi donné : cette catégorie n'existe que de 2015 à 2017, aucun modèle ne peut la distinguer de `Vehicle loan or lease`.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Pour l'approche LLM, créer un fichier `.env` à la racine (jamais versionné) :

```
MISTRAL_API_KEY=votre_clé
```

## Utilisation

1. `01_exploration.ipynb` : génère les fichiers de données.
2. `02_evaluation_llm.ipynb` : à exécuter **cellule par cellule** (les cellules 💰 appellent Mistral et coûtent quelques centimes).
3. `03_evaluation_ml.ipynb` : gratuit.

## Résultats

Sur les **mêmes 1 000 réclamations du test** :

| Mesure                        | LLM (Mistral Small, prompt v4) | ML (TF-IDF + régression logistique) |
| ----------------------------- | ------------------------------ | ----------------------------------- |
| Accuracy                      | 0,815                          | **0,839**                           |
| **F1 macro** (principale)     | 0,624                          | **0,726**                           |
| F1 macro hors `Consumer Loan` | 0,738                          | **0,751**                           |
| Temps par réclamation         | 690 ms                         | **0,16 ms**                         |
| Coût pour 1 000 réclamations  | ≈ 0,11 $                       | ≈ 0                                 |

- **Prompt v4** : le prompt de base plus les 5 réclamations les plus proches du train comme exemples. Il a gagné 9 points d'accuracy sur la version simple.
- **Limites** : sur 1 000 réclamations, la marge d'erreur est d'environ ±2,5 points. L'écart d'accuracy entre les deux approches est donc dans la marge. Les petites classes (15 à 26 réclamations) sont très incertaines.

**Recommandation : le Machine Learning classique.** Précision au moins équivalente, réponse instantanée, coût d'utilisation quasi nul et résultats reproductibles. Le LLM reste un plan B si les catégories changent souvent.

## Mission 3 : service ML

Le service Python (export du modèle, workflow GitHub Actions, API FastAPI `POST /tags`) est dans le même dépôt que l'application, dans [`ml-service/`](https://github.com/florent-lalot/dev-ia-P12/tree/main/ml-service) de [dev-ia-P12](https://github.com/florent-lalot/dev-ia-P12). Le modèle versionné (`modele.pkl` et `metriques.json`) est dans la [release v1.0.0](https://github.com/florent-lalot/dev-ia-P12/releases/tag/v1.0.0) de ce dépôt.

Une première release v1.0.0 existe aussi ici, pour l'historique : la référence est celle de `dev-ia-P12`.

Deux limites à connaître : un modèle de classification répond toujours par l'une de ses catégories (un texte incompréhensible reçoit donc quand même une étiquette, un score de confiance avec `predict_proba` permettrait de le signaler), et un fichier `pickle` ne doit être chargé que s'il est de confiance, car il peut exécuter du code.

## Avancement

- [x] Mission 1 : exploration, évaluation LLM, évaluation ML, diaporama et recommandation
- [x] Mission 2 : mise en place de l'approche LLM dans l'application ZenAssist ([dev-ia-P12](https://github.com/florent-lalot/dev-ia-P12), tag [`mission-2-llm`](https://github.com/florent-lalot/dev-ia-P12/tree/mission-2-llm))
- [x] Mission 3 : mise en place de l'approche Machine Learning, dans le même dépôt que l'application ([dev-ia-P12](https://github.com/florent-lalot/dev-ia-P12), branche `main`)
  - [x] Export et versionnement du modèle avec GitHub Actions (`ml-service/`, release v1.0.0)
  - [x] API FastAPI (`POST /tags`)
  - [x] L'application ZenAssist appelle l'API