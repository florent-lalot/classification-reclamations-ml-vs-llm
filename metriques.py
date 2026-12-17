from sklearn.metrics import accuracy_score, f1_score

CLASSE_OBSOLETE = "Consumer Loan"


def evaluer(y_true, y_pred, duree_s):
    """Retourne les métriques d'une approche. duree_s = temps total de prédiction en secondes."""
    labels_actuels = [l for l in sorted(set(y_true)) if l != CLASSE_OBSOLETE]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_macro_hors_consumer_loan": f1_score(y_true, y_pred, labels=labels_actuels, average="macro"),
        "f1_pondere": f1_score(y_true, y_pred, average="weighted"),
        "temps_ms_par_reclamation": duree_s / len(y_true) * 1000,
    }