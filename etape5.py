import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Charger le fichier de test officiel
url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt"

colonnes = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

test = pd.read_csv(url, header=None, names=colonnes)
test = test.drop(columns=["difficulty"])

y_officiel = (test["label"] != "normal").astype(int)
X_officiel = test.drop(columns=["label"])
X_officiel = pd.get_dummies(X_officiel, columns=["protocol_type", "service", "flag"])

# 2. Aligner les colonnes sur celles de l'entraînement
X_train = pd.read_csv("X_train.csv")
X_officiel = X_officiel.reindex(columns=X_train.columns, fill_value=0)

print("Connexions de test :", len(X_officiel))
print("Part d'attaques :", round(y_officiel.mean() * 100, 1), "%\n")

# 3. Évaluer chaque modèle
resultats = []
for nom in ["baseline", "regression_logistique", "random_forest"]:
    modele = joblib.load(f"{nom}.joblib")
    y_pred = modele.predict(X_officiel)
    resultats.append({
        "modele": nom,
        "accuracy": accuracy_score(y_officiel, y_pred),
        "precision": precision_score(y_officiel, y_pred, zero_division=0),
        "rappel": recall_score(y_officiel, y_pred),
        "f1": f1_score(y_officiel, y_pred),
    })
    if nom == "random_forest":
        test["prediction"] = y_pred

print(pd.DataFrame(resultats).round(3).to_string(index=False))

# 4. Rappel du Random Forest pour chaque type d'attaque
attaques = test[test["label"] != "normal"]
par_type = attaques.groupby("label")["prediction"].agg(["mean", "count"])
par_type.columns = ["detectee", "nombre"]
print("\nPart détectée par type d'attaque (Random Forest) :")
print(par_type.sort_values("detectee").round(2).to_string())

# 5. Importance des colonnes
rf = joblib.load("random_forest.joblib")
importances = pd.Series(rf.feature_importances_, index=X_train.columns)
top = importances.sort_values(ascending=False).head(15)
print("\nTop 15 des colonnes les plus importantes :")
print(top.round(3).to_string())

top.sort_values().plot(kind="barh", figsize=(8, 6), color="steelblue")
plt.title("Importance des colonnes (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("importance_colonnes.png", dpi=150)
plt.show()