import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Charger les données
url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"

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

df = pd.read_csv(url, header=None, names=colonnes)

# 2. Nettoyer
df = df.drop(columns=["difficulty"])      # colonne inutile pour le modèle
print("Valeurs manquantes :", df.isnull().sum().sum())
print("Doublons :", df.duplicated().sum())
df = df.drop_duplicates()

# 3. Créer la réponse : 0 = normal, 1 = attaque
y = (df["label"] != "normal").astype(int)
X = df.drop(columns=["label"])

# 4. Transformer le texte en nombres
# le modele ne comprend que les nombres , donc on encode les cathégories en colonnes 0/1 pour ne pas lui faire croire qu'il existe un ordre entre elles
X = pd.get_dummies(X, columns=["protocol_type", "service", "flag"])

# 5. Séparer entraînement (80 %) et test (20 %)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Taille de X :", X.shape)
print("Entraînement :", X_train.shape, " Test :", X_test.shape)
print("Part d'attaques dans y :", round(y.mean() * 100, 1), "%")

# 6. Sauvegarder pour l'étape 3
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)