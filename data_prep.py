import pandas as pd
import numpy as np

# Pour la reproductibilité
np.random.seed(42)

def generate_bank_data(n_samples=10000):
    data = pd.DataFrame({
        'ID_Client': range(1, n_samples + 1),
        'Age': np.random.randint(18, 80, n_samples),
        'Revenu_Annuel': np.random.normal(35000, 15000, n_samples).clip(15000),
        'Score_Credit': np.random.randint(300, 850, n_samples),
        'Ratio_Endettement': np.random.uniform(0.1, 0.6, n_samples)
    })
    
    # Simulation de la logique de défaut (Logique métier)
    # Plus le score est bas et l'endettement haut, plus le défaut est probable
    logit = (0.005 * (850 - data['Score_Credit'])) + (5 * data['Ratio_Endettement']) - 4
    prob = 1 / (1 + np.exp(-logit))
    data['Default'] = np.random.binomial(1, prob)
    
    return data

if __name__ == "__main__":
    df = generate_bank_data()
    df.to_csv('portefeuille_credit.csv', index=False)
    print("✅ Fichier 'portefeuille_credit.csv' généré avec succès !")
    print(df.head())