"""TP5 - DAG mlops_entrainement :
verifier_donnees -> entrainer_modele x4 (expand) -> porte_qualite -> promouvoir -> exporter
"""
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task
from airflow.exceptions import AirflowFailException

ROOT = Path("/home/vboxuser/churn-mlops")
sys.path.insert(0, str(ROOT))

SEUIL_AUC = float(os.getenv("SEUIL_AUC", "0.75"))

CONFIGS = [
    {"model": "logreg", "C": 0.1},
    {"model": "logreg", "C": 1.0},
    {"model": "rf", "n_estimators": 200, "max_depth": 6},
    {"model": "rf", "n_estimators": 300, "max_depth": None},
]


@dag(
    dag_id="mlops_entrainement",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=10)},
    tags=["mlops", "mlflow"],
)
def mlops_entrainement():

    @task
    def verifier_donnees():
        from src.train import DATA_PATH, charger_donnees, configurer_mlflow
        if not DATA_PATH.exists():
            raise AirflowFailException("Fichier introuvable : %s" % DATA_PATH)
        X, y = charger_donnees()
        if len(X) == 0:
            raise AirflowFailException("Jeu de donnees vide")
        configurer_mlflow()
        print("Donnees OK : %d lignes, %d colonnes" % (len(X), X.shape[1]))
        return len(X)

    @task
    def entrainer_modele(config):
        from src.train import entrainer
        res = entrainer(None, **config)
        return res["auc"]

    @task
    def porte_qualite(aucs):
        aucs = list(aucs)
        meilleure = max(aucs)
        print("AUC des runs :", aucs, "| meilleure :", meilleure, "| seuil :", SEUIL_AUC)
        if meilleure < SEUIL_AUC:
            raise AirflowFailException(
                "Porte qualite : meilleure AUC %.4f < %.2f" % (meilleure, SEUIL_AUC)
            )
        return meilleure

    @task
    def promouvoir(meilleure_auc):
        from src.promote import promouvoir_meilleur
        return promouvoir_meilleur()

    @task
    def exporter(champion):
        from src.promote import exporter_champion
        return exporter_champion()

    verif = verifier_donnees()
    aucs = entrainer_modele.expand(config=CONFIGS)
    verif >> aucs
    gate = porte_qualite(aucs)
    champion = promouvoir(gate)
    exporter(champion)


mlops_entrainement()
