import pandas as pd
import pandera as pa
import pytest
from src.schema import schema
from src.pipeline import nettoyer

RAW = "data/raw/clients.csv"


def test_donnees_brutes_violent_le_contrat():
    brut = pd.read_csv(RAW)
    with pytest.raises(pa.errors.SchemaErrors):
        schema.validate(brut, lazy=True)


def test_donnees_nettoyees_respectent_le_contrat():
    propre = nettoyer(pd.read_csv(RAW))
    schema.validate(propre, lazy=True)  # lève une erreur si violation


def test_taux_de_churn_plausible():
    propre = nettoyer(pd.read_csv(RAW))
    taux = propre["churn"].mean()
    assert 0.10 <= taux <= 0.60
