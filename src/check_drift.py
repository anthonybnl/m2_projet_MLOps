"""Contrôle de dérive entre un nouveau lot de vins et les données du dernier entraînement.

Pour chaque variable, on mesure l'écart de moyenne en nombre d'écarts-types de la
référence. Le drift_score est l'écart de la variable qui a le plus bougé.
"""
import argparse
import os

import mlflow
import pandas as pd
from dotenv import load_dotenv

from train import TARGET

EXPERIMENT = "wine-monitoring"

load_dotenv()


def drift_by_column(new, ref):
    features = [c for c in ref.columns if c != TARGET]
    # une colonne constante dans la référence ferait une division par zéro
    std = ref[features].std().replace(0, 1)
    ecarts = (new[features].mean() - ref[features].mean()).abs() / std
    return ecarts.sort_values(ascending=False)


def check_drift(new_path, ref_path, threshold):
    """Renvoie True s'il faut réentraîner."""
    if not os.path.exists(ref_path):
        print("Aucune donnée de référence : premier entraînement.")
        return True

    new = pd.read_csv(new_path, index_col=0)
    ref = pd.read_csv(ref_path, index_col=0)
    ecarts = drift_by_column(new, ref)
    drift_score = float(ecarts.iloc[0])
    drift_detected = drift_score > threshold

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="drift-check"):
        mlflow.log_params({"new_data": new_path, "reference": ref_path, "threshold": threshold})
        mlflow.log_metric("drift_score", drift_score)
        mlflow.log_metrics({f"drift_{col}": float(v) for col, v in ecarts.items()})
        mlflow.log_metric("taux_bon_vin", float(new[TARGET].mean()))
        mlflow.set_tag("variable_max", ecarts.index[0])
        mlflow.set_tag("decision", "réentraîner" if drift_detected else "rien à faire")

    print("Variables qui ont le plus bougé :")
    print(ecarts.head(5).round(3).to_string())
    decision = "dérive, on réentraîne" if drift_detected else "pas de dérive, on garde le modèle"
    print(f"drift_score = {drift_score:.3f} (seuil {threshold}) : {decision}")
    return drift_detected


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new", default="data/wine_clean.csv", help="données préparées du nouveau lot")
    parser.add_argument("--ref", default="data/reference.csv", help="données du dernier entraînement")
    parser.add_argument("--threshold", type=float, default=0.2, help="seuil de dérive")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Vérification de dérive pour le nouveau lot : {args.new}")
    print(f"Données de référence : {args.ref}")
    check_drift(args.new, args.ref, args.threshold)
