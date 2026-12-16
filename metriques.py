from sklearn.metrics import accuracy_score, f1_score


def evaluer(y_true, y_pred, duree_s):
    """Retourne les métriques d'une approche. duree_s = temps total de prédiction en secondes."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_pondere": f1_score(y_true, y_pred, average="weighted"),
        "temps_ms_par_reclamation": duree_s / len(y_true) * 1000,
    }