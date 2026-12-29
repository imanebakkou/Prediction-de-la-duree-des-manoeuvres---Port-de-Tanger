"""
Exporte les metadonnees necessaires pour construire l'interface (app.py) :
- liste des variables numeriques avec min/max/mediane
- liste des variables categorielles avec leurs valeurs les plus frequentes
- classement des variables par importance (pour savoir lesquelles afficher
  en priorite dans le formulaire)

A executer APRES 03_final_model.py (le modele final doit deja exister).
"""
import os
import json
import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS_DIR = os.path.join(HERE, "outputs")

X_train, X_test, y_train, y_test, categorical_cols = joblib.load(
    os.path.join(HERE, "split_data.pkl")
)
model = joblib.load(os.path.join(OUTPUTS_DIR, "xgboost_duree_manoeuvre_tanger.pkl"))

numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

# --- Classement des variables par importance (les plus utiles en premier) ---
importances = model.feature_importances_
order = np.argsort(importances)[::-1]
feature_importance_rank = [X_train.columns[i] for i in order]

# --- Metadonnees numeriques ---
numeric_meta = {}
for c in numeric_cols:
    col = X_train[c].dropna()
    numeric_meta[c] = {
        "min": float(col.min()),
        "max": float(col.max()),
        "median": float(col.median()),
        "mean": float(col.mean()),
    }

# --- Metadonnees categorielles ---
# On garde la liste COMPLETE des categories, dans le meme ordre que celui
# utilise a l'entrainement (necessaire pour que l'encodage categoriel de
# XGBoost soit coherent entre entrainement et prediction), et separement
# une liste "affichage" limitee aux valeurs les plus frequentes (pour ne
# pas avoir des menus deroulants de 2700 elements dans l'interface).
MAX_CATEGORIES_DISPLAY = 60
categorical_meta = {}
for c in categorical_cols:
    all_categories = list(X_train[c].cat.categories.astype(str))
    counts = X_train[c].value_counts()
    top_values = [str(v) for v in counts.head(MAX_CATEGORIES_DISPLAY).index.tolist()]
    categorical_meta[c] = {
        "all_categories": all_categories,
        "values_display": top_values,
        "default": top_values[0] if top_values else (all_categories[0] if all_categories else ""),
    }

metadata = {
    "feature_order": list(X_train.columns),
    "feature_importance_rank": feature_importance_rank,
    "numeric_features": numeric_meta,
    "categorical_features": categorical_meta,
    "target": "ManoeuvreDuration_min",
}

with open(os.path.join(HERE, "feature_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("Metadonnees exportees dans feature_metadata.json")
print(f"{len(numeric_cols)} variables numeriques, {len(categorical_cols)} variables categorielles")
print("Top 10 variables les plus importantes :")
for name in feature_importance_rank[:10]:
    print(f"  - {name}")
