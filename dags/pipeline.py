"""DAG pipeline complet dataset Wine Quality"""

import sys
from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import Param, dag, task

BASE = "/opt/airflow"  # dossier du projet dans le conteneur
sys.path.insert(0, f"{BASE}/src")  # pour importer les fonctions des scripts

CLEAN = "data/wine_clean.csv"  # données préparées du lot en cours
REFERENCE = "data/reference.csv"  # données de référence pour la détection de dérive


@dag(
    schedule="@monthly",  # chaque mois, un nouveau lot de clients arrive
    start_date=datetime(2026, 11, 1),
    catchup=False,
    tags=["mlops", "tp3"],
    # Paramètres modifiables au lancement (bouton « Trigger » de l'interface)
    params={
        "raw_file_red_wine": Param(
            "data/winequality-red.csv",
            type="string",
            description="Fichier brut du lot à traiter (vins rouges)",
        ),
        "raw_file_white_wine": Param(
            "data/winequality-white.csv",
            type="string",
            description="Fichier brut du lot à traiter (vins blancs)",
        ),
        "drift_threshold": Param(
            0.2,
            type="number",
            description="Seuil de dérive au-delà duquel on réentraîne",
        ),
        # paramètre choix du modèle : liste déroulante avec les modèles disponibles
        "model_choice": Param(
            "rf",
            enum=["rf", "logreg", "hgbc"],
            description="Choix du modèle à entraîner",
        ),
    },
)
def wine_quality_pipeline():

    # Preprocessing
    preprocessing = BashOperator(
        task_id="preprocessing",
        # bash_command=f"python src/prepare_data.py --red {{{{ params.raw_file_red_wine }}}} --white {{{{ params.raw_file_white_wine }}}} --out {CLEAN}",
        bash_command=f"python src/prepare_data.py --red {{{{ params.raw_file_red_wine }}}} --white {{{{ params.raw_file_white_wine }}}} --out {CLEAN}",
        cwd=BASE,
    )

    # Monitoring : s'il n'y a pas de dérive, les tâches suivantes sont sautées (skipped)
    @task.short_circuit
    def check_drift(params=None):
        from check_drift import check_drift as compute

        return compute(
            f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}", params["drift_threshold"]
        )

    # Training
    train = BashOperator(
        task_id="train",
        bash_command=(
            f"python src/train.py --data {CLEAN} --model {{{{ params.model_choice }}}} --class_weight balanced"
        ),
        cwd=BASE,
    )

    # On enregistre le modèle seulement s'il est meilleur que le modèle de référence
    @task
    def register_if_better():
        from register_if_better import register_if_better as decide

        decide(f"{BASE}/{CLEAN}", f"{BASE}/{REFERENCE}")

    preprocessing >> check_drift() >> train >> register_if_better()


wine_quality_pipeline()
