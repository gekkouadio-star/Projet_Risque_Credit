import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
import matplotlib.pyplot as plt

# 1. Chargement
df = pd.read_csv('portefeuille_credit.csv')

# 2. Sélection des variables explicatives (Features) et de la cible (Target)
# On exclut l'ID car il n'a pas de valeur prédictive
features = ['Age', 'Revenu_Annuel', 'Score_Credit', 'Ratio_Endettement']
X = df[features]
y = df['Default']

# 3. Split Train/Test (80% pour apprendre, 20% pour tester)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entraînement du modèle Bâlois
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 5. Prédiction des probabilités (La fameuse PD !)
# predict_proba renvoie [Probabilité de 0, Probabilité de 1]. On prend l'indice 1.
y_pd = model.predict_proba(X_test)[:, 1]

# 6. Évaluation : Calcul de l'AUC et du Gini
auc = roc_auc_score(y_test, y_pd)
gini = 2 * auc - 1

print(f"--- Résultats du Modèle PD ---")
print(f"AUC (Area Under Curve) : {auc:.4f}")
print(f"Coefficient de Gini      : {gini:.4f}")
print("\nCoefficients du modèle (Interprétabilité) :")
for feat, coef in zip(features, model.coef_[0]):
    print(f"{feat}: {coef:.4f}")