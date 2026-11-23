"""TP5 - Entrainement + suivi MLflow du modele de churn."""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/processed/clients_clean.csv"
TRACKING_URI = "sqlite:///" + str(ROOT / "mlflow.db")
EXPERIENCE = "churn-telecom"
NOM_MODELE = "churn-model"
SEED = 42


def configurer_mlflow():
    """Base SQLite + experience (artefacts dans ./mlruns, chemin absolu)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIENCE) is None:
        mlflow.create_experiment(
            EXPERIENCE, artifact_location=(ROOT / "mlruns").as_uri()
        )
    mlflow.set_experiment(EXPERIENCE)


def charger_donnees(chemin=None):
    """Retourne X, y (nettoyage minimal, le reste est dans le pipeline)."""
    df = pd.read_csv(chemin or DATA_PATH)
    df = df.drop_duplicates()
    cible = next((c for c in df.columns if c.lower() == "churn"), None)
    if cible is None:
        raise ValueError("Colonne 'churn' introuvable. Colonnes : %s" % list(df.columns))
    df = df.dropna(subset=[cible])
    y = df[cible]
    if y.dtype == object:
        y = (
            y.astype(str).str.strip().str.lower()
            .isin(["yes", "oui", "1", "true", "vrai"]).astype(int)
        )
    else:
        y = y.astype(int)
    X = df.drop(columns=[cible])
    # on retire les identifiants (une valeur unique par ligne)
    ids = [
        c for c in X.columns
        if X[c].nunique() == len(X)
        and (X[c].dtype == object or pd.api.types.is_integer_dtype(X[c]))
    ]
    X = X.drop(columns=ids)
    if "data_go_mois" in X.columns:  # valeurs negatives = anomalies
        X.loc[X["data_go_mois"] < 0, "data_go_mois"] = np.nan
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("float64")
    return X, y


def construire_pipeline(X, model, C, n_estimators, max_depth):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=1000)
    elif model == "rf":
        clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=SEED, n_jobs=1,
        )
    else:
        raise ValueError("model doit etre 'logreg' ou 'rf'")
    return Pipeline([("prep", prep), ("clf", clf)])


def _git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                           capture_output=True, text=True)
        return r.stdout.strip() or "inconnu"
    except Exception:
        return "inconnu"


def entrainer(data=None, model="logreg", C=1.0, n_estimators=200, max_depth=None):
    configurer_mlflow()
    chemin = Path(data) if data else DATA_PATH
    X, y = charger_donnees(chemin)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    pipe = construire_pipeline(X, model, C, n_estimators, max_depth)

    if model == "logreg":
        nom_run = "logreg_C%s" % C
    else:
        nom_run = "rf_%s_arbres_prof_%s" % (n_estimators, max_depth)

    with mlflow.start_run(run_name=nom_run) as run:
        # --- parametres ---
        params = {"model": model, "test_size": 0.2, "random_state": SEED,
                  "n_lignes": len(X), "n_features": X.shape[1]}
        if model == "logreg":
            params["C"] = C
        else:
            params["n_estimators"] = n_estimators
            params["max_depth"] = max_depth
        mlflow.log_params(params)

        # --- entrainement ---
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        # --- metriques ---
        mlflow.log_metrics({
            "auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, pred),
            "accuracy": accuracy_score(y_test, pred),
            "auc_train": roc_auc_score(y_train, pipe.predict_proba(X_train)[:, 1]),
        })

        # --- reproductibilite (question 3) ---
        mlflow.set_tags({
            "git_commit": _git_commit(),
            "donnees_fichier": str(chemin.name),
            "donnees_md5": hashlib.md5(chemin.read_bytes()).hexdigest(),
            "python": sys.version.split()[0],
        })
        gel = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                             capture_output=True, text=True).stdout
        mlflow.log_text(gel, "requirements_freeze.txt")

        # --- modele + signature + registre ---
        signature = infer_signature(X_train, pipe.predict_proba(X_train))
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(3),
            registered_model_name=NOM_MODELE,
        )
        auc = float(roc_auc_score(y_test, proba))
        print("Run %s | AUC=%.4f F1=%.4f" % (nom_run, auc, f1_score(y_test, pred)))
        return {"run_id": run.info.run_id, "auc": auc, "run_name": nom_run}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="logreg", choices=["logreg", "rf"])
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=None)
    a = p.parse_args()
    entrainer(None, a.model, a.C, a.n_estimators, a.max_depth)
