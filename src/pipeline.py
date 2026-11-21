import pandas as pd
from src.schema import CAT_VALUES, NUM_COLS


def nettoyer(df: pd.DataFrame) -> pd.DataFrame:
    """Fonction pure : ne modifie pas df, retourne un nouveau DataFrame."""
    df = df.copy()
    # 1. suppression des doublons
    df = df.drop_duplicates(subset="client_id", keep="first")
    # 2. négatifs -> manquants
    for c in NUM_COLS:
        df.loc[df[c] < 0, c] = float("nan")
    # 3. imputation par la médiane
    for c in NUM_COLS:
        df[c] = df[c].fillna(df[c].median())
    # (sécurité) catégories manquantes -> mode
    for c in CAT_VALUES:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mode()[0])
    return df.reset_index(drop=True)


if __name__ == "__main__":
    brut = pd.read_csv("data/raw/clients.csv")
    nettoyer(brut).to_csv("data/processed/clients_clean.csv", index=False)
    print("Fichier propre écrit : data/processed/clients_clean.csv")
