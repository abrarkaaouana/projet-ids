# =====================================================================
# dashboard.py : tableau de bord du projet IDS
# Lancement : streamlit run dashboard.py
# =====================================================================

# --- 1. Les outils dont on a besoin ----------------------------------
import pandas as pd      # pour manipuler les tableaux de données
import joblib            # pour recharger le modèle sauvegardé à l'étape 3
import streamlit as st   # pour créer la page web du tableau de bord

# --- 2. Réglages de la page ------------------------------------------
# Titre de l'onglet du navigateur et page en pleine largeur
st.set_page_config(page_title="IDS - Détection d'intrusions", layout="wide")

# Titre principal et petite ligne de description sous le titre
st.title("Détection d'intrusions réseau par Machine Learning")
st.caption("Projet personnel - jeu de données NSL-KDD")

# --- 3. Les colonnes que le modèle connaît ----------------------------
# On lit seulement la première ligne de X_train.csv (nrows=0 : aucune donnée,
# juste les noms de colonnes). Ces noms servent plus bas à mettre le fichier
# de l'utilisateur dans le même format que celui de l'entraînement.
colonnes_train = pd.read_csv("X_train.csv", nrows=0).columns

# Les 41 noms de colonnes du format NSL-KDD, dans l'ordre du fichier.
# (Le fichier d'origine n'a pas de titres, on les remet nous-mêmes.)
noms_41 = [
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
    "dst_host_srv_rerror_rate",
]

# --- 4. Trois onglets -------------------------------------------------
# st.tabs crée les onglets en haut de la page. Chaque variable (tab1, tab2,
# tab3) représente un onglet : tout ce qui est écrit dans "with tabX:"
# s'affiche dans cet onglet.
tab1, tab2, tab3 = st.tabs(["Résultats", "Analyser un fichier", "À propos"])

# =====================================================================
# ONGLET 1 : les résultats de l'étape 4 (aucun calcul, on affiche)
# =====================================================================
with tab1:
    st.subheader("Comparaison des modèles sur le jeu de test")

    # Tableau des métriques sauvegardé par etape4.py
    st.dataframe(pd.read_csv("resultats.csv"), use_container_width=True)

    # Images sauvegardées par etape4.py et etape5.py
    st.image("matrices_confusion.png", caption="Matrices de confusion")
    st.image("importance_colonnes.png", caption="Colonnes les plus importantes")

# =====================================================================
# ONGLET 2 : analyser un fichier envoyé par l'utilisateur
# =====================================================================
with tab2:
    st.subheader("Analyser un fichier de connexions réseau")
    st.write("Le fichier doit avoir le format NSL-KDD (41 colonnes, sans titres). "
             "Les fichiers à 42 ou 43 colonnes (avec étiquette) sont acceptés.")

    # Bouton pour choisir un fichier. 'fichier' vaut None tant que
    # personne n'a rien chargé.
    fichier = st.file_uploader("Choisir un fichier", type=["csv", "txt"])

    # Tout ce qui suit ne s'exécute que si un fichier a été chargé
    if fichier is not None:
        # header=None : le fichier n'a pas de ligne de titres
        df = pd.read_csv(fichier, header=None)

        # Vérification : si le nombre de colonnes est faux, on s'arrête
        # avec un message clair (df.shape[1] = nombre de colonnes).
        if df.shape[1] not in (41, 42, 43):
            st.error(f"Format invalide : {df.shape[1]} colonnes au lieu de 41 à 43.")
        else:
            # On garde seulement les 41 premières colonnes (on retire
            # l'étiquette et la difficulté si elles sont présentes)
            df = df.iloc[:, :41]
            df.columns = noms_41   # on remet les noms de colonnes

            # Même préparation qu'aux étapes 2 et 5 :
            # 1) transformer le texte en colonnes 0/1 (one-hot encoding)
            X = pd.get_dummies(df, columns=["protocol_type", "service", "flag"])
            # 2) mettre exactement les mêmes colonnes que pendant
            #    l'entraînement (les colonnes manquantes sont mises à 0)
            X = X.reindex(columns=colonnes_train, fill_value=0)

            # Recharger le Random Forest entraîné à l'étape 3
            modele = joblib.load("random_forest.joblib")

            # predict_proba donne deux colonnes : proba de "normal" et proba
            # d'"attaque". [:, 1] garde la deuxième : la probabilité d'attaque.
            df["probabilite_attaque"] = modele.predict_proba(X)[:, 1].round(3)

            # Verdict : "attaque" si la probabilité est d'au moins 50 %
            df["verdict"] = (df["probabilite_attaque"] >= 0.5).map(
                {True: "attaque", False: "normal"})

            # Compter les connexions suspectes
            nb_att = int((df["verdict"] == "attaque").sum())

            # Trois grands chiffres côte à côte
            c1, c2, c3 = st.columns(3)
            c1.metric("Connexions analysées", len(df))
            c2.metric("Suspectes", nb_att)
            c3.metric("Part suspecte", f"{nb_att / len(df) * 100:.1f} %")

            # Les 50 connexions les plus suspectes, de la plus à la moins
            # probable (ascending=False : ordre décroissant)
            st.write("Connexions les plus suspectes :")
            st.dataframe(df.sort_values("probabilite_attaque", ascending=False)
                           .head(50), use_container_width=True)

# =====================================================================
# ONGLET 3 : à propos et limites (important pour la présentation)
# =====================================================================
with tab3:
    # st.markdown permet d'écrire du texte mis en forme (listes, gras...)
    st.markdown("""
**Données :** NSL-KDD, jeu académique ancien.  
**Modèle utilisé :** Random Forest (100 arbres).  
**Limites :**
- ne fonctionne que sur des connexions au format NSL-KDD ;
- les scores sur le test aléatoire sont optimistes ;
- ce n'est pas un IDS prêt à protéger un vrai réseau.
""")