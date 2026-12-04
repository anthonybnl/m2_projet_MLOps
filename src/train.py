"""Entraînement du modèle de détection des bons vins, suivi avec MLflow."""
import argparse

import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import (HistGradientBoostingClassifier,RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, fbeta_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (FixedThresholdClassifier, TunedThresholdClassifierCV,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "bon_vin"
EXPERIMENT = "wine"

# Chargement des variables d'environnement
load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/wine_clean.csv")
    parser.add_argument("--model", default="logreg", choices=["logreg", "rf", "hgbc"])
    parser.add_argument("--class_weight", default="balanced", choices=["none", "balanced"])
    parser.add_argument("--test_size", type=float, default=0.3)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--max_depth", type=int, default=None)
    parser.add_argument("--beta", type=float, default=0.5)
    return parser.parse_args()


def build_model(args):
    cw = None if args.class_weight == "none" else args.class_weight
    if args.model == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(class_weight=cw, max_iter=1000))
    if args.model == "hgbc":
        return HistGradientBoostingClassifier(max_iter=args.n_estimators,
                                              max_depth=args.max_depth,
                                              class_weight=cw, random_state=42)
    return RandomForestClassifier(n_estimators=args.n_estimators,
                                  max_depth=args.max_depth,
                                  class_weight=cw, random_state=42
                                  , n_jobs=-1)


def train_model(args, X_train, y_train):
    # seuil choisi en validation croisée, sans toucher au jeu de test
    scorer = make_scorer(fbeta_score, beta=args.beta, zero_division=0)
    recherche = TunedThresholdClassifierCV(build_model(args), scoring=scorer,
                                           cv=5, random_state=42)
    recherche.fit(X_train, y_train)
    seuil = float(recherche.best_threshold_)

    print(f"Seuil retenu : {seuil}")

    # predict applique directement le seuil retenu
    model = FixedThresholdClassifier(build_model(args), threshold=seuil)
    model.fit(X_train, y_train)
    return model, seuil


def evaluate(model, X_test, y_test, beta):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "f05": fbeta_score(y_test, y_pred, beta=beta, zero_division=0),
        "auc": roc_auc_score(y_test, y_proba),
    }


def main():
    args = parse_args()

    df = pd.read_csv(args.data, index_col=0)
    X = df.drop(columns=[TARGET]).astype("float64")
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y)

    mlflow.set_experiment(EXPERIMENT)
    run_name = f"{args.model}-{args.class_weight}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(vars(args))

        model, seuil = train_model(args, X_train, y_train)
        mlflow.log_param("seuil", seuil)
        metrics = evaluate(model, X_test, y_test, args.beta)
        mlflow.log_metrics(metrics)

        signature = mlflow.models.infer_signature(X_test, model.predict(X_test))
        info = mlflow.sklearn.log_model(model, name="model", signature=signature,
                                        input_example=X_test.head(3),
                                        skops_trusted_types=[
                                            "sklearn.tree._tree.Tree",
                                            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
        mlflow.set_tag("model_uri", info.model_uri)

        for k, v in metrics.items():
            print(f"{k:>10} : {v:.3f}")
        print("Run :", mlflow.active_run().info.run_id)


if __name__ == "__main__":
    main()
