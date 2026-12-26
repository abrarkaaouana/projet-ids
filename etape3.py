import pandas as pd
import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# 1. Charger les données préparées à l'étape 2
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv")["label"]

# 2. Définir les trois modèles
# j'ai comparé une baeline , un modele lineaire simple et un modele d'ensemble , pour voir si la complexité supplementaire apporte vraiment quelque chose
modeles = {
    "baseline": DummyClassifier(strategy="most_frequent"),
    "regression_logistique": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}

# 3. Entraîner et sauvegarder chaque modèle
for nom, modele in modeles.items():
    modele.fit(X_train, y_train)
    score = modele.score(X_train, y_train)
    print(f"{nom} : précision sur l'entraînement = {score:.3f}")
    joblib.dump(modele, f"{nom}.joblib")