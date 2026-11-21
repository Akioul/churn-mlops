import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task

# Le dossier du projet = parent du dossier dags/
PROJECT = str(Path(__file__).resolve().parents[1])
RAW = f"{PROJECT}/data/raw/clients.csv"
EXTRAIT = f"{PROJECT}/data/airflow/extrait.csv"
CLEAN = f"{PROJECT}/data/airflow/clients_clean.csv"
PUBLIE = f"{PROJECT}/data/published/clients_clean.csv"


@dag(
    dag_id="dataops_preparation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=10)},
    tags=["dataops", "tp"],
)
def dataops_preparation():

    @task
    def extraire() -> str:
        os.makedirs(os.path.dirname(EXTRAIT), exist_ok=True)
        shutil.copy(RAW, EXTRAIT)
        return EXTRAIT  # on retourne un CHEMIN, pas un DataFrame

    @task
    def nettoyer_donnees(chemin_brut: str) -> str:
        sys.path.insert(0, PROJECT)
        import pandas as pd
        from src.pipeline import nettoyer

        df = pd.read_csv(chemin_brut)
        nettoyer(df).to_csv(CLEAN, index=False)
        return CLEAN

    @task
    def valider_donnees(chemin_propre: str) -> str:
        sys.path.insert(0, PROJECT)
        import pandas as pd
        from src.schema import schema

        df = pd.read_csv(chemin_propre)
        schema.validate(df, lazy=True)  # lève SchemaErrors -> la tâche échoue
        return chemin_propre

    @task
    def publier(chemin_valide: str) -> str:
        os.makedirs(os.path.dirname(PUBLIE), exist_ok=True)
        shutil.copy(chemin_valide, PUBLIE)
        return PUBLIE

    publier(valider_donnees(nettoyer_donnees(extraire())))


dataops_preparation()
