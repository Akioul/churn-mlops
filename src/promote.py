"""TP5 - Promotion du meilleur modele (alias 'champion') et export joblib."""
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.train import NOM_MODELE, ROOT, TRACKING_URI

ALIAS = "champion"


def lister_versions():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    lignes = []
    for v in client.search_model_versions("name='%s'" % NOM_MODELE):
        run = client.get_run(v.run_id)
        auc = run.data.metrics.get("auc")
        if auc is not None:
            lignes.append({
                "version": int(v.version),
                "run_name": run.info.run_name,
                "auc": float(auc),
            })
    return sorted(lignes, key=lambda d: d["version"])


def promouvoir_meilleur():
    """Donne l'alias 'champion' a la version de meilleure AUC."""
    lignes = lister_versions()
    if not lignes:
        raise RuntimeError("Aucune version de %s dans le registre" % NOM_MODELE)
    meilleure = max(lignes, key=lambda d: d["auc"])
    MlflowClient().set_registered_model_alias(
        NOM_MODELE, ALIAS, str(meilleure["version"])
    )
    print("Champion = version %d (%s), AUC=%.4f"
          % (meilleure["version"], meilleure["run_name"], meilleure["auc"]))
    return meilleure


def exporter_champion():
    """Sauvegarde le modele champion dans model/model.joblib."""
    mlflow.set_tracking_uri(TRACKING_URI)
    modele = mlflow.sklearn.load_model("models:/%s@%s" % (NOM_MODELE, ALIAS))
    dossier = ROOT / "model"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / "model.joblib"
    joblib.dump(modele, chemin)
    print("Modele exporte dans", chemin)
    return str(chemin)


if __name__ == "__main__":
    print("Versions du registre :")
    for l in lister_versions():
        print("  ", l)
    promouvoir_meilleur()
    exporter_champion()
