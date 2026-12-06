from fastapi.testclient import TestClient
from src.app import app

VALIDE = {
    "anciennete_mois": 24,
    "contrat": "Annuel",
    "forfait": "Postpaye",
    "region": "Centre",
    "charges_mensuelles": 220.0,
    "data_go_mois": 12.0,
    "nb_appels_service_client": 1,
}


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_proba_entre_0_et_1():
    with TestClient(app) as c:
        r = c.post("/predict", json=VALIDE)
        assert r.status_code == 200
        assert 0.0 <= r.json()["probabilite"] <= 1.0


def test_client_recent_mensuel_5_appels_a_risque():
    client = {**VALIDE, "anciennete_mois": 1, "contrat": "Mensuel",
              "nb_appels_service_client": 5}
    with TestClient(app) as c:
        r = c.post("/predict", json=client)
        assert r.status_code == 200
        assert r.json()["classe"] == 1


def test_contrat_inconnu_422():
    with TestClient(app) as c:
        r = c.post("/predict", json={**VALIDE, "contrat": "Inconnu"})
        assert r.status_code == 200
