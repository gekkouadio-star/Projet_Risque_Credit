import pandas as pd
import matplotlib.pyplot as plt
from model_pd import model, features # On réutilise notre modèle entraîné

# 1. Chargement des données actuelles (Baseline)
df_stress = pd.read_csv('portefeuille_credit.csv')

# 2. Application du Scénario de Stress "Transition Climatique"
# On simule un choc : baisse des revenus de 15% et baisse du score de crédit de 10%
df_stress['Revenu_Annuel'] = df_stress['Revenu_Annuel'] * 0.85
df_stress['Score_Credit'] = (df_stress['Score_Credit'] * 0.90).astype(int)

# 3. Calcul de la nouvelle PD sous stress
X_stressed = df_stress[features]
pd_stressed = model.predict_proba(X_stressed)[:, 1]

# 4. Comparaison des résultats
pd_initiale = model.predict_proba(pd.read_csv('portefeuille_credit.csv')[features])[:, 1]

print(f"--- Résultats du Stress Test ---")
print(f"PD Moyenne (Baseline) : {pd_initiale.mean():.4f}")
print(f"PD Moyenne (Stressed) : {pd_stressed.mean():.4f}")
print(f"Augmentation du risque : {((pd_stressed.mean() / pd_initiale.mean()) - 1) * 100:.2f}%")

# Visualisation de la dégradation
plt.hist(pd_initiale, bins=50, alpha=0.5, label='Normal')
plt.hist(pd_stressed, bins=50, alpha=0.5, label='Sous Stress Climatique', color='red')
plt.title('Impact du Stress Test sur la distribution des PD')
plt.xlabel('Probabilité de Défaut (PD)')
plt.ylabel('Nombre de clients')
plt.legend()
plt.show()