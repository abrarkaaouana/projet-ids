import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)

# 1. Charger le jeu de test (jamais vu pendant l'entraînement)
X_test = pd.read_csv("X_test.csv")
y_test = pd.read_csv("y_test.csv")["label"]

noms = ["baseline", "regression_logistique", "random_forest"]
resultats = []

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, nom in zip(axes, noms):
    # 2. Recharger le modèle et faire ses prédictions
    modele = joblib.load(f"{nom}.joblib")
    y_pred = modele.predict(X_test)

    # 3. Calculer les métriques
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    resultats.append({
        "modele": nom,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "rappel": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "attaques_ratees": fn,
        "fausses_alertes": fp,
    })

    # 4. Dessiner la matrice de confusion
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["normal", "attaque"],
        cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(nom)

# 5. Afficher et sauvegarder
tableau = pd.DataFrame(resultats).round(3)
print(tableau.to_string(index=False))

tableau.to_csv("resultats.csv", index=False)
plt.tight_layout()
plt.savefig("matrices_confusion.png", dpi=150)
plt.show() 