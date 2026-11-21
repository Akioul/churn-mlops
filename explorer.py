import pandas as pd

df = pd.read_csv("data/raw/clients.csv")

print("=== COLONNES ===")
print(df.dtypes)
print("\nNombre de lignes :", len(df))
print("client_id en double :", df["client_id"].duplicated().sum())
print("\n=== VALEURS MANQUANTES PAR COLONNE ===")
print(df.isna().sum())
print("\ndata_go_mois négatifs :", (df["data_go_mois"] < 0).sum())
print("\nTaux de churn :", round(df["churn"].mean() * 100, 2), "%")

print("\n=== VALEURS DES COLONNES CATÉGORIELLES ===")
for c in ["contrat", "forfait", "region"]:
    print(c, "->", df[c].dropna().unique().tolist())
