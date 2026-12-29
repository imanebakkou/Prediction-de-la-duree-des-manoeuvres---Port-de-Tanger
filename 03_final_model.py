import os
"""
Entrainement du modele final XGBoost (meilleurs hyperparametres trouves),
evaluation sur le jeu de test, sauvegarde du modele et des graphiques.
"""
import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb

RANDOM_STATE = 42

X_train, X_test, y_train, y_test, categorical_cols = joblib.load(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_data.pkl")
)
best_params = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_params.pkl"))
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

print("Meilleurs hyperparametres utilises :")
print(json.dumps(best_params, indent=2))

model = xgb.XGBRegressor(
    **best_params,
    tree_method="hist",
    enable_categorical=True,
    random_state=RANDOM_STATE,
    n_jobs=1,
)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------------
pred_train = model.predict(X_train)
pred_test = model.predict(X_test)

metrics = {
    "R2_train": r2_score(y_train, pred_train),
    "R2_test": r2_score(y_test, pred_test),
    "MAE_test_min": mean_absolute_error(y_test, pred_test),
    "RMSE_test_min": float(np.sqrt(mean_squared_error(y_test, pred_test))),
}
print("\n=== Performance du modele final ===")
for k, v in metrics.items():
    print(f"{k} = {v:.4f}")

with open(os.path.join(OUTPUTS_DIR, "metrics.json"), "w") as f:
    json.dump({"best_params": best_params, **metrics}, f, indent=2)

# ---------------------------------------------------------------------------
# SAUVEGARDE DU MODELE
# ---------------------------------------------------------------------------
model.save_model(os.path.join(OUTPUTS_DIR, "xgboost_duree_manoeuvre_tanger.json"))
joblib.dump(model, os.path.join(OUTPUTS_DIR, "xgboost_duree_manoeuvre_tanger.pkl"))

# ---------------------------------------------------------------------------
# GRAPHIQUE 1 : Predictions vs Reel
# ---------------------------------------------------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred_test, alpha=0.15, s=8, color="#2563eb")
lims = [0, max(y_test.max(), pred_test.max())]
plt.plot(lims, lims, "r--", linewidth=1.5, label="Prediction parfaite")
plt.xlabel("Duree reelle (min)")
plt.ylabel("Duree predite (min)")
plt.title(f"Predictions vs Reel (R2 test = {metrics['R2_test']:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "predictions_vs_reel.png"), dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# GRAPHIQUE 2 : Importance des variables (top 20)
# ---------------------------------------------------------------------------
importances = model.feature_importances_
feat_names = X_train.columns
order = np.argsort(importances)[-20:]

plt.figure(figsize=(8, 8))
plt.barh(range(len(order)), importances[order], color="#0ea5a4")
plt.yticks(range(len(order)), [feat_names[i] for i in order])
plt.xlabel("Importance (gain)")
plt.title("Top 20 variables les plus importantes")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=150)
plt.close()

print(f"\nModele et graphiques sauvegardes dans {OUTPUTS_DIR}")
print("Etape 3 terminee.")
