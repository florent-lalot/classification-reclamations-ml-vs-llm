"""Entraîne le modèle ML retenu (TF-IDF + régression logistique) et l'exporte.

Sorties, dans le dossier --sortie :
- modele.pkl     : modèle complet (TF-IDF + classifieur), au format pickle
- metriques.json : métriques du modèle sur l'échantillon de test (1 000 réclamations)
"""
import argparse
import json
import pickle
import time
import urllib.request
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from metriques import evaluer

DATASET_URL = (
    "https://s3.eu-west-1.amazonaws.com/course.oc-static.com/"
    "projects/2464_D%C3%A9veloppeur_IA/P12/dataset.csv"
)

# Mêmes regroupements que dans 01_exploration.ipynb
REGROUPEMENTS = {
    "Credit reporting": "Credit reporting, credit repair services, or other personal consumer reports",
    "Payday loan": "Payday loan, title loan, or personal loan",
    "Money transfers": "Money transfer, virtual currency, or money service",
    "Virtual currency": "Money transfer, virtual currency, or money service",
    "Credit card": "Credit card or prepaid card",
    "Prepaid card": "Credit card or prepaid card",
    "Bank account or service": "Checking or savings account",
}
CLASSE_ABANDONNEE = "Other financial service"


def charger_donnees(chemin):
    """Nettoie le dataset comme dans 01_exploration.ipynb, puis le sépare en train / test."""
    if not chemin.exists():
        print("Téléchargement du dataset...")
        urllib.request.urlretrieve(DATASET_URL, chemin)

    df = pd.read_csv(chemin, low_memory=False)
    df = df[["Tag", "Consumer Claim"]].dropna()
    df["label"] = df["Tag"].replace(REGROUPEMENTS)

    # Textes associés à plusieurs labels : supprimés
    nb_labels = df.groupby("Consumer Claim")["label"].nunique()
    contradictoires = nb_labels[nb_labels > 1].index
    df = df[~df["Consumer Claim"].isin(contradictoires)]

    # Copies exactes : on garde la première. Classe trop hétérogène : abandonnée.
    df = df.drop_duplicates(subset=["Consumer Claim", "label"]).reset_index(drop=True)
    df = df[df["label"] != CLASSE_ABANDONNEE].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["Consumer Claim"], df["label"],
        test_size=0.2, stratify=df["label"], random_state=42,
    )
    train = pd.DataFrame({"text": X_train, "label": y_train})
    test = pd.DataFrame({"text": X_test, "label": y_test})

    # Même échantillon de test que dans les notebooks 02 et 03
    _, test_sample = train_test_split(
        test, test_size=1000, stratify=test["label"], random_state=42,
    )
    return train, test_sample.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="dataset.csv",
                        help="chemin du dataset (téléchargé s'il est absent)")
    parser.add_argument("--sortie", default=".",
                        help="dossier où écrire modele.pkl et metriques.json")
    args = parser.parse_args()

    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    train, test_sample = charger_donnees(Path(args.dataset))
    print(f"Train : {len(train)} | Test (échantillon) : {len(test_sample)}")

    modele = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50_000, min_df=3, sublinear_tf=True, stop_words="english")),
        ("classifieur", LogisticRegression(max_iter=1000)),
    ])

    debut = time.time()
    modele.fit(train["text"], train["label"])
    duree_entrainement = time.time() - debut
    print(f"Entraînement : {duree_entrainement:.0f} s")

    debut = time.time()
    pred = modele.predict(test_sample["text"])
    duree_prediction = time.time() - debut

    metriques = evaluer(test_sample["label"], pred, duree_prediction)
    print(metriques)

    with open(sortie / "modele.pkl", "wb") as f:
        pickle.dump(modele, f)

    resultat = {
        "modele": "TF-IDF + régression logistique",
        "scikit_learn": sklearn.__version__,
        "entrainement_s": round(duree_entrainement),
        "reclamations_train": len(train),
        "reclamations_test": len(test_sample),
        "metriques": {nom: round(float(valeur), 4) for nom, valeur in metriques.items()},
    }
    with open(sortie / "metriques.json", "w", encoding="utf-8") as f:
        json.dump(resultat, f, ensure_ascii=False, indent=2)

    print(f"Fichiers écrits dans : {sortie.resolve()}")


if __name__ == "__main__":
    main()