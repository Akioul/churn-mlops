"""TP5 - Charge models:/churn-model@champion et predit le churn de 3 clients."""
import mlflow
import mlflow.sklearn

from src.train import TRACKING_URI, charger_donnees

mlflow.set_tracking_uri(TRACKING_URI)
modele = mlflow.sklearn.load_model("models:/churn-model@champion")

X, y = charger_donnees()
clients = X.sample(3, random_state=1)
proba = modele.predict_proba(clients)[:, 1]

for (idx, ligne), p in zip(clients.iterrows(), proba):
    print("Client (ligne %s) : proba de churn = %.1f %% | churn reel = %d"
          % (idx, 100 * p, y.loc[idx]))
