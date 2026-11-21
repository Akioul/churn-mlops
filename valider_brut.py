import pandas as pd
import pandera as pa
from src.schema import schema

df = pd.read_csv("data/raw/clients.csv")
try:
    schema.validate(df, lazy=True)
    print("Aucune violation")
except pa.errors.SchemaErrors as e:
    print("Nombre total de violations :", len(e.failure_cases))
    print("\nRésumé par colonne et règle :")
    print(e.failure_cases.groupby(["column", "check"]).size())
    print("\nExemples :")
    print(e.failure_cases[["column", "check", "failure_case"]].head(10).to_string())
