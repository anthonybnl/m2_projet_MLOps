"""Champion / challenger : le modèle en service n'est remplacé que si le nouveau fait mieux.

Le challenger est le dernier run réussi de train.py, le champion est la version du
Registry qui porte l'alias "champion". Les deux sont comparés sur le même jeu de test.
"""
import argparse
import shutil

import mlflow
import pandas as pd
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import fbeta_score
from sklearn.model_selection import train_test_split

from train import EXPERIMENT, TARGET

MODEL_NAME = "wine-model"
# F0.5 : la precision compte plus que le recall, sans ignorer ce dernier
METRIC = "f05"

load_dotenv()


def register_if_better(data_path, ref_path):
    client = MlflowClient()

    runs = mlflow.search_runs(experiment_names=[EXPERIMENT],
                              filter_string="attributes.status = 'FINISHED'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if runs.empty:
        raise RuntimeError(f"Aucun run terminé dans l'expérience {EXPERIMENT}, lancer train.py d'abord")
    challenger = runs.iloc[0]
    challenger_score = challenger[f"metrics.{METRIC}"]
    print(f"Challenger : {challenger['tags.mlflow.runName']} ({METRIC} = {challenger_score:.3f})")

    try:
        champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        champion = None

    if champion is None:
        print("Aucun champion : le challenger devient le premier champion.")
        better = True
    else:
        df = pd.read_csv(data_path, index_col=0)
        X = df.drop(columns=[TARGET]).astype("float64")
        y = df[TARGET]
        # même découpage que le run du challenger
        _, X_test, _, y_test = train_test_split(X, y, test_size=float(challenger["params.test_size"]),
                                                random_state=42, stratify=y)
        model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion")
        champion_score = fbeta_score(y_test, model.predict(X_test), beta=0.5, zero_division=0)
        print(f"Champion : version {champion.version} ({METRIC} = {champion_score:.3f} sur les mêmes données)")
        better = challenger_score > champion_score

    if better:
        version = mlflow.register_model(challenger["tags.model_uri"], MODEL_NAME)
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
        print(f"Nouveau champion : {MODEL_NAME} version {version.version}")
    else:
        print("Le champion reste en service.")

    # ces données servent de référence au prochain contrôle de dérive
    shutil.copy(data_path, ref_path)
    return better


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/wine_clean.csv")
    parser.add_argument("--ref", default="data/reference.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    register_if_better(args.data, args.ref)
