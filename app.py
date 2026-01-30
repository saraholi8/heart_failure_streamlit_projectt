import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Heart Failure Prediction",
    layout="wide"
)

# ======================
# Chargement des données
# ======================
@st.cache_data
def load_data():
    return pd.read_csv("heart.csv")

df = load_data()

# Chargement du modèle
model = joblib.load("model.pkl")

# ======================
# SIDEBAR
# ======================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Aller à la page :",
    ["🏠 Accueil", "📊 Exploration", "⚠️ Détection de biais", "🤖 Prédiction"]
)

# ======================
# PAGE 1 : ACCUEIL
# ======================
if page == "🏠 Accueil":
    st.title("❤️ Heart Failure Prediction")
    st.write("""
    Cette application Streamlit a pour objectif d’analyser un dataset médical
    afin de prédire le risque de maladie cardiaque et d’identifier d’éventuels biais
    liés à l’âge et au genre.

    **Dataset :** Heart Failure Prediction  
    **Parcours :** A – Détection de biais
    """)

# ======================
# PAGE 2 : EXPLORATION
# ======================
elif page == "📊 Exploration":
    st.title("📊 Exploration des données")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Nombre de lignes", df.shape[0])
    col2.metric("Nombre de colonnes", df.shape[1])
    col3.metric("Valeurs manquantes", df.isnull().sum().sum())
    col4.metric(
        "Taux Heart Disease",
        f"{df['HeartDisease'].mean()*100:.1f}%"
    )

    st.subheader("Aperçu du dataset")
    st.dataframe(df.head())

    st.subheader("Distribution de la variable cible")
    fig = px.histogram(df, x="HeartDisease")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribution de l'âge")
    fig = px.histogram(df, x="Age", nbins=20)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matrice de corrélation (variables numériques)")
    df_numeric = df.select_dtypes(include=["int64", "float64"])

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df_numeric.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# ======================
# PAGE 3 : DÉTECTION DE BIAIS
# ======================
elif page == "⚠️ Détection de biais":
    st.title("⚠️ Analyse des biais")

    st.subheader("Biais selon le genre")
    fig = px.bar(
        df.groupby(["Sex", "HeartDisease"])
        .size()
        .reset_index(name="count"),
        x="Sex",
        y="count",
        color="HeartDisease",
        barmode="group"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Biais selon l'âge")
    df["AgeGroup"] = pd.cut(
        df["Age"],
        bins=[0, 40, 60, 100],
        labels=["Jeune", "Adulte", "Senior"]
    )

    fig = px.bar(
        df.groupby(["AgeGroup", "HeartDisease"])
        .size()
        .reset_index(name="count"),
        x="AgeGroup",
        y="count",
        color="HeartDisease",
        barmode="group"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Interprétation :**
    - Les seniors présentent un taux plus élevé de maladies cardiaques.
    - Des différences apparaissent également entre les genres.
    - Ces biais peuvent influencer les décisions médicales automatisées.
    """)

# ======================
# PAGE 4 : PRÉDICTION
# ======================
elif page == "🤖 Prédiction":
    st.title("🤖 Prédiction du risque")

    st.subheader("Entrer les informations du patient")

    # ===== VARIABLES NUMÉRIQUES =====
    age = st.number_input("Âge", min_value=1, max_value=120, value=50)

    sex = st.selectbox("Sexe", ["M", "F"])
    sex = 1 if sex == "M" else 0

    resting_bp = st.number_input("Tension au repos", min_value=0, value=120)
    cholesterol = st.number_input("Cholestérol", min_value=0, value=200)
    max_hr = st.number_input("Fréquence cardiaque max", min_value=0, value=150)
    oldpeak = st.number_input("Oldpeak", min_value=0.0, value=1.0)

    fasting_bs = st.selectbox("Glycémie à jeun > 120 mg/dl ?", ["Non", "Oui"])
    fasting_bs = 1 if fasting_bs == "Oui" else 0

    # ===== VARIABLES CATÉGORIELLES ENCODÉES =====
    chest_pain = st.selectbox(
        "Type de douleur thoracique",
        ["ATA", "NAP", "ASY", "TA"]
    )
    chest_pain_map = {"ATA": 0, "NAP": 1, "ASY": 2, "TA": 3}
    chest_pain = chest_pain_map[chest_pain]

    resting_ecg = st.selectbox(
        "ECG au repos",
        ["Normal", "ST", "LVH"]
    )
    resting_ecg_map = {"Normal": 0, "ST": 1, "LVH": 2}
    resting_ecg = resting_ecg_map[resting_ecg]

    exercise_angina = st.selectbox(
        "Angine à l'effort",
        ["N", "Y"]
    )
    exercise_angina = 1 if exercise_angina == "Y" else 0

    st_slope = st.selectbox(
        "Pente du segment ST",
        ["Up", "Flat", "Down"]
    )
    st_slope_map = {"Up": 0, "Flat": 1, "Down": 2}
    st_slope = st_slope_map[st_slope]

    # ===== DATAFRAME FINAL (ORDRE CRITIQUE) =====
    input_data = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "ChestPainType": [chest_pain],
        "RestingBP": [resting_bp],
        "Cholesterol": [cholesterol],
        "FastingBS": [fasting_bs],
        "RestingECG": [resting_ecg],
        "MaxHR": [max_hr],
        "ExerciseAngina": [exercise_angina],
        "Oldpeak": [oldpeak],
        "ST_Slope": [st_slope]
    })

    if st.button("Prédire"):
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.error("⚠️ Risque élevé de maladie cardiaque")
        else:
            st.success("✅ Risque faible de maladie cardiaque")
