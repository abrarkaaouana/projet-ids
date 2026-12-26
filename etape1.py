import pandas as pd 
#telecharger_le_fichier_de_données_NSL_KDD_depuis_internet_et_le_met_dans_un_tableau_df
url = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt"
df = pd.read_csv(url, header=None)  

print(df.shape)    #nombre_de_lignes_et_de_colonnes_la_taille_de_tableau
print(df.head())    #les_5_premieres_lignes
print(df[41].value_counts())   # les_types_de_connexions_chaque_ligne_decrit_une_connexion