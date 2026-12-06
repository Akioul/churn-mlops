import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.getenv("MODEL_PATH", "model/model.joblib"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0")

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)   # chargé une seule fois au démarrage
    yield
    state["model"] = None


app = FastAPI(title="Churn API", version=MODEL_VERSION, lifespan=lifespan)


class Client(BaseModel):
    anciennete_mois: int = Field(..., ge=0, le=120)
    contrat: Literal["Mensuel", "Annuel", "Biennal"]
    forfait: Literal["Prepaye", "Postpaye", "Pro"]
    region: Literal["Oriental", "Centre", "Sud", "Nord"]
    charges_mensuelles: float = Field(..., ge=0, le=2000)
    data_go_mois: float = Field(..., ge=0, le=500)
    nb_appels_service_client: int = Field(..., ge=0, le=50)


class Prediction(BaseModel):
    probabilite: float
    classe: int
    version_modele: str


def _probas(clients: List[Client]):
    df = pd.DataFrame([c.model_dump() for c in clients])
    modele = state["model"]
    cols = getattr(modele, "feature_names_in_", None)
    if cols is not None:
        df = df[list(cols)]
    return modele.predict_proba(df)[:, 1]


def _sortie(p: float) -> Prediction:
    return Prediction(probabilite=float(p), classe=int(p >= 0.5),
                      version_modele=MODEL_VERSION)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None,
            "version": MODEL_VERSION}


@app.post("/predict", response_model=Prediction)
def predict(client: Client):
    return _sortie(_probas([client])[0])


@app.post("/predict_batch", response_model=List[Prediction])
def predict_batch(clients: List[Client]):
    return [_sortie(p) for p in _probas(clients)]
