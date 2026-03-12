import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from model_pd import model, X_test, y_test, y_pd # On importe les résultats précédents

# 1. Calcul de la courbe de calibration (Reliability Diagram)
prob_true, prob_pred = calibration_curve(y_test, y_pd, n_bins=10)

# 2. Visualisation
plt.figure(figsize=(8, 6))
plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label='Modèle PD')

# La ligne de perfection (y = x)
plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Parfaite Calibration')

plt.xlabel('Probabilité de défaut prédite (PD)')
plt.ylabel('Fréquence de défaut réelle')
plt.title('Backtesting : Test de Calibration (Reliability Diagram)')
plt.legend()
plt.grid(True)
plt.show()

# 3. Calcul du Brier Score (Mesure de l'erreur quadratique de la prédiction)
from sklearn.metrics import brier_score_loss
bs = brier_score_loss(y_test, y_pd)
print(f"Brier Score : {bs:.4f} (Plus il est proche de 0, mieux c'est)")