import pandas as pd

df = pd.read_csv("data/raw/clients.csv")
ligne = df.iloc[[0]].copy()
ligne["client_id"] = "C049999999"
ligne["contrat"] = "Hebdo"
pd.concat([df, ligne]).to_csv("data/raw/clients.csv", index=False)
print("Ligne corrompue ajoutée")
