import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Chargement des données
df = pd.read_csv('portefeuille_credit.csv')

# 2. Analyse du taux de défaut global (Target)
taux_defaut = df['Default'].mean() * 100
print(f"Taux de défaut moyen du portefeuille : {taux_defaut:.2f}%")

# 3. Visualisation de la séparation des classes
plt.figure(figsize=(12, 5))

# Sous-graphique 1 : Score de Crédit vs Défaut
plt.subplot(1, 2, 1)
sns.boxplot(x='Default', y='Score_Credit', data=df, palette='Set2')
plt.title('Distribution du Score de Crédit par Statut de Défaut')

# Sous-graphique 2 : Ratio d'endettement vs Défaut
plt.subplot(1, 2, 2)
sns.boxplot(x='Default', y='Ratio_Endettement', data=df, palette='Set1')
plt.title("Impact de l'Endettement sur le Défaut")

plt.tight_layout()
plt.show()

# 4. Matrice de corrélation
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Corrélation entre les variables Bâloises")
plt.show()