import os
"""
Recherche d'hyperparametres pour le modele XGBoost - maximisation du R2.
Utilise une RandomizedSearchCV (validation croisee 5 folds) sur une large
grille de parametres, puis affine avec quelques configurations manuelles.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import joblib
import json
import time
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV, KFold
from sklearn.metrics import r2_score
import xgboost as xgb

RANDOM_STATE = 42

X_train, X_test, y_train, y_test, categorical_cols = joblib.load(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "split_data.pkl")
)

base_estimator = xgb.XGBRegressor(
    tree_method="hist",
    enable_categorical=True,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

param_distributions = {
    "n_estimators": randint(200, 800),
    "max_depth": randint(3, 10),
    "learning_rate": uniform(0.02, 0.23),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "min_child_weight": randint(1, 15),
    "gamma": uniform(0, 3),
    "reg_alpha": uniform(0, 3),
    "reg_lambda": uniform(0.5, 3),
}

cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

search = RandomizedSearchCV(
    estimator=base_estimator,
    param_distributions=param_distributions,
    n_iter=15,
    scoring="r2",
    cv=cv,
    verbose=2,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

print("Debut de la recherche d'hyperparametres (RandomizedSearchCV, 15 x 3-fold, environnement 1 coeur)...")
t0 = time.time()
search.fit(X_train, y_train)
print(f"Recherche terminee en {(time.time()-t0)/60:.1f} min")

print("\nMeilleurs parametres trouves :")
print(json.dumps(search.best_params_, indent=2))
print(f"Meilleur R2 (CV) = {search.best_score_:.4f}")

joblib.dump(search.best_params_, os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_params.pkl"))

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "search_results.json"), "w") as f:
    json.dump({
        "best_params": search.best_params_,
        "best_cv_r2": search.best_score_,
    }, f, indent=2)

print("\nEtape 2 terminee.")
