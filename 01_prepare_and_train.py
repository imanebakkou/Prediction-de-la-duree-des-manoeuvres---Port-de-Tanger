"""
Modele de prediction de la duree des manoeuvres - Port de Tanger Ville
Algorithme : XGBoost (XGBRegressor)
Contient une fonction de validation croisee (CV) utilisee pour la recherche
d'hyperparametres qui maximise le R2.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import joblib
import json

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. CHARGEMENT DES DONNEES
# ---------------------------------------------------------------------------
import os

print("Chargement des donnees...")
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fichier_fusionne.csv")

try:
    # Moteur C (rapide) - standard, gere les champs entre guillemets contenant des virgules
    df = pd.read_csv(CSV_PATH, engine="c")
except pd.errors.ParserError as e:
    # Si le fichier contient des lignes malformees (colonnes en trop/en moins,
    # souvent du a une reexportation via Excel), on retente en ignorant
    # uniquement les lignes fautives plutot que de planter.
    print(f"Attention : erreur de parsing avec le moteur standard ({e}).")
    print("Nouvelle tentative avec on_bad_lines='skip' (les lignes malformees seront ignorees)...")
    df = pd.read_csv(CSV_PATH, engine="python", on_bad_lines="skip")

print("Dimensions initiales :", df.shape)

TARGET = "ManoeuvreDuration_min"

# ---------------------------------------------------------------------------
# 2. SUPPRESSION DES COLONNES A FUITE DE DONNEES (data leakage)
#    -> Toute colonne qui decrit directement le debut/fin REEL du mouvement,
#       ou des evenements qui ne sont connus qu'une fois la manoeuvre
#       terminee, doit etre retiree car elle "revele" la duree cible.
# ---------------------------------------------------------------------------
leakage_cols = [
    # Debut/fin reels du mouvement -> duree = fin - debut (fuite directe)
    "Mouvement_ActualStartDate_annee", "Mouvement_ActualStartDate_mois",
    "Mouvement_ActualStartDate_jour", "Mouvement_ActualStartDate_jour_semaine",
    "Mouvement_ActualStartDate_heure",
    "Mouvement_ActualFinishDate_annee", "Mouvement_ActualFinishDate_mois",
    "Mouvement_ActualFinishDate_jour", "Mouvement_ActualFinishDate_jour_semaine",
    "Mouvement_ActualFinishDate_heure",
    # Horodatage texte brut du mouvement (redondant avec les colonnes ETA)
    "Mouvement_TimePassingEntrance",
    # Evenements reels connus seulement a l'arrivee/depart effectif du navire
    "Visit_ATA_annee", "Visit_ATA_mois", "Visit_ATA_jour",
    "Visit_ATA_jour_semaine", "Visit_ATA_heure",
    "Visit_ATD_annee", "Visit_ATD_mois", "Visit_ATD_jour",
    "Visit_ATD_jour_semaine", "Visit_ATD_heure",
    "JettyArrival_annee", "JettyArrival_mois", "JettyArrival_jour",
    "JettyArrival_jour_semaine", "JettyArrival_heure",
    "JettyDeparture_annee", "JettyDeparture_mois", "JettyDeparture_jour",
    "JettyDeparture_jour_semaine", "JettyDeparture_heure",
    "PortLimitArrival_annee", "PortLimitArrival_mois", "PortLimitArrival_jour",
    "PortLimitArrival_jour_semaine", "PortLimitArrival_heure",
    "PortLimitDeparture_annee", "PortLimitDeparture_mois", "PortLimitDeparture_jour",
    "PortLimitDeparture_jour_semaine", "PortLimitDeparture_heure",
    # Statut connu seulement a la fin
    "VisitStatusID", "Status",
]
leakage_cols = [c for c in leakage_cols if c in df.columns]
df = df.drop(columns=leakage_cols)
print(f"Colonnes retirees (fuite de donnees) : {len(leakage_cols)}")
print("Dimensions apres nettoyage :", df.shape)

# ---------------------------------------------------------------------------
# 3. SUPPRESSION DES LIGNES SANS CIBLE + FILTRAGE DES VALEURS ABERRANTES
#    EXTREMES (le 99.5eme percentile est garde comme borne haute)
# ---------------------------------------------------------------------------
df = df.dropna(subset=[TARGET])
upper_bound = df[TARGET].quantile(0.995)
before = len(df)
df = df[df[TARGET] <= upper_bound]
print(f"Lignes retirees (outliers > {upper_bound:.0f} min, 99.5e percentile) : {before - len(df)}")

# ---------------------------------------------------------------------------
# 4. DEFINITION DES VARIABLES CATEGORIELLES / NUMERIQUES
# ---------------------------------------------------------------------------
categorical_cols = [
    "ResourceName", "ResourceType", "ServiceName", "VesselName",
    "BerthName", "Charterer", "AgentID", "nomAgentMaritime", "typeNavire",
]
categorical_cols = [c for c in categorical_cols if c in df.columns]

y = df[TARGET].astype(float)
X = df.drop(columns=[TARGET])

for c in categorical_cols:
    X[c] = X[c].astype("category")

numeric_cols = [c for c in X.columns if c not in categorical_cols]
print(f"Variables categorielles ({len(categorical_cols)}) : {categorical_cols}")
print(f"Variables numeriques ({len(numeric_cols)})")

# ---------------------------------------------------------------------------
# 5. SPLIT TRAIN / TEST
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train : {X_train.shape}, Test : {X_test.shape}")


# ---------------------------------------------------------------------------
# 6. FONCTION DE VALIDATION CROISEE (CV)
#    Calcule le R2 moyen d'un jeu d'hyperparametres via K-Fold CV.
# ---------------------------------------------------------------------------
def cv_r2_score(params, X_tr, y_tr, n_splits=5, random_state=RANDOM_STATE):
    """
    Fonction de validation croisee (CV) : entraine un XGBRegressor avec les
    hyperparametres 'params' sur n_splits folds et renvoie le R2 moyen +
    l'ecart-type sur les folds de validation.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_tr), start=1):
        X_f_tr, X_f_val = X_tr.iloc[tr_idx], X_tr.iloc[val_idx]
        y_f_tr, y_f_val = y_tr.iloc[tr_idx], y_tr.iloc[val_idx]

        model = xgb.XGBRegressor(
            **params,
            tree_method="hist",
            enable_categorical=True,
            random_state=random_state,
            n_jobs=-1,
        )
        model.fit(X_f_tr, y_f_tr)
        preds = model.predict(X_f_val)
        r2 = r2_score(y_f_val, preds)
        scores.append(r2)
        print(f"    fold {fold}/{n_splits} -> R2 = {r2:.4f}")

    return float(np.mean(scores)), float(np.std(scores))


# ---------------------------------------------------------------------------
# 7. MODELE DE BASE (parametres par defaut) - point de reference
# ---------------------------------------------------------------------------
print("\n=== Modele de base (parametres par defaut) ===")
baseline_params = dict(n_estimators=300, learning_rate=0.1, max_depth=6)
mean_r2, std_r2 = cv_r2_score(baseline_params, X_train, y_train, n_splits=5)
print(f"R2 moyen CV (baseline) = {mean_r2:.4f} (+/- {std_r2:.4f})")

results = {"baseline_cv_r2_mean": mean_r2, "baseline_cv_r2_std": std_r2,
           "baseline_params": baseline_params}

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(OUT_DIR, "baseline_results.json"), "w") as f:
    json.dump(results, f, indent=2)

# Sauvegarde des objets pour l'etape suivante (recherche d'hyperparametres)
joblib.dump((X_train, X_test, y_train, y_test, categorical_cols),
            os.path.join(OUT_DIR, "split_data.pkl"))

print("\nEtape 1 terminee. Donnees preparees et modele de base evalue.")
