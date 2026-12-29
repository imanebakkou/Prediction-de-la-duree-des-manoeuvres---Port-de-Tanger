"""
Interface web simple (Streamlit) pour le modele de prediction de la duree
des manoeuvres - Port de Tanger Ville.

A executer APRES 01, 02, 03 et 04 (le modele et feature_metadata.json
doivent deja exister).

Lancement :
    streamlit run app_streamlit.py
"""
import os
import json
import joblib
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "xgboost_duree_manoeuvre_tanger.pkl")
METADATA_PATH = os.path.join(HERE, "feature_metadata.json")

st.set_page_config(page_title="Duree de manoeuvre - Port de Tanger", page_icon="🚢", layout="wide")


@st.cache_resource
def load_model_and_metadata():

    if not os.path.exists(MODEL_PATH):
        import gdown

        url = "https://drive.google.com/uc?id=1A8v-nbcarQi-RxPMyjHDD9aZFCrVHGeu"
        gdown.download(url, MODEL_PATH, quiet=False)

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


model, METADATA = load_model_and_metadata()

FEATURE_ORDER = METADATA["feature_order"]
NUMERIC_FEATURES = METADATA["numeric_features"]
CATEGORICAL_FEATURES = METADATA["categorical_features"]
IMPORTANCE_RANK = METADATA["feature_importance_rank"]

# Seules les N variables les plus importantes sont affichees dans le
# formulaire (interface volontairement simple). Les autres variables
# gardent leur valeur par defaut (mediane / valeur la plus frequente).
N_FIELDS = 9
DISPLAYED_FEATURES = IMPORTANCE_RANK[:N_FIELDS]

# ---------------------------------------------------------------------------
# EN-TETE
# ---------------------------------------------------------------------------
st.title("🚢 Prediction de la duree des manoeuvres - Port de Tanger")
st.caption("Modele XGBoost - renseignez les principales caracteristiques ci-dessous")

st.subheader("Predire la duree d'une manoeuvre")

# ---------------------------------------------------------------------------
# FORMULAIRE (3 colonnes, uniquement les variables les plus importantes)
# ---------------------------------------------------------------------------
values = {}
cols = st.columns(3)

for i, feat in enumerate(DISPLAYED_FEATURES):
    col = cols[i % 3]
    with col:
        if feat in CATEGORICAL_FEATURES:
            meta = CATEGORICAL_FEATURES[feat]
            options = meta["values_display"]
            values[feat] = st.selectbox(feat, options, index=0, key=feat)
        else:
            meta = NUMERIC_FEATURES[feat]
            default = round(meta["median"], 2)
            step = 1.0 if abs(meta["max"] - meta["min"]) > 20 else 0.1
            values[feat] = st.number_input(
                feat, value=float(default), step=step, key=feat
            )

st.write("")
predict_clicked = st.button("Predire la duree", type="primary")

# ---------------------------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------------------------
if predict_clicked:
    row_data = {}
    for feat in FEATURE_ORDER:
        if feat in values:
            row_data[feat] = values[feat]
        elif feat in CATEGORICAL_FEATURES:
            row_data[feat] = CATEGORICAL_FEATURES[feat]["default"]
        else:
            row_data[feat] = NUMERIC_FEATURES[feat]["median"]

    df_row = pd.DataFrame([row_data])[FEATURE_ORDER]

    for c in CATEGORICAL_FEATURES:
        all_cats = CATEGORICAL_FEATURES[c]["all_categories"]
        df_row[c] = pd.Categorical(df_row[c], categories=all_cats)
    for c in NUMERIC_FEATURES:
        df_row[c] = df_row[c].astype(float)

    prediction = max(0.0, float(model.predict(df_row)[0]))
    heures = prediction / 60

    st.success(f"⏱️ Duree predite : **{prediction:.1f} minutes** (~{heures:.1f} heures)")
