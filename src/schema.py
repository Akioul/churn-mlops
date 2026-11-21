from pandera import Column, Check, DataFrameSchema

CAT_VALUES = {
    "contrat": ["Mensuel", "Annuel", "Biennal"],
    "forfait": ["Prepaye", "Postpaye", "Pro"],
    "region": ["Oriental", "Centre", "Sud", "Nord"],
}
# Colonnes numériques (sauf client_id et churn)
NUM_COLS = [
    "anciennete_mois",
    "charges_mensuelles",
    "data_go_mois",
    "nb_appels_service_client",
]

colonnes = {
    "client_id": Column(str, unique=True, nullable=False),
    "churn": Column(int, Check.isin([0, 1]), nullable=False, coerce=True),
}
for nom, valeurs in CAT_VALUES.items():
    colonnes[nom] = Column(str, Check.isin(valeurs), nullable=False)
for nom in NUM_COLS:
    colonnes[nom] = Column(float, Check.ge(0), nullable=False, coerce=True)

schema = DataFrameSchema(colonnes, strict=True)  # strict=True : aucune colonne en trop
