# heart_failure_streamlit_projectt
 Description des maladies cardiaques
# ❤️ Heart Failure Prediction – Application Streamlit

## 📌 Description du projet

Ce projet consiste à développer une **application Streamlit** permettant :

* d’explorer un dataset médical,
* d’analyser des **biais potentiels** liés à l’âge et au genre,
* de **prédire le risque de maladie cardiaque** à l’aide d’un modèle de Machine Learning pré‑entraîné.

L’application s’inscrit dans un **parcours de détection de biais** appliqué à un cas réel du domaine médical.

---

## 📊 Dataset

* **Nom** : `heart.csv`
* **Sujet** : Prédiction de maladies cardiaques
* **Variable cible** : `HeartDisease` (0 = faible risque, 1 = risque élevé)

### Variables principales

* Age
* Sex
* ChestPainType
* RestingBP
* Cholesterol
* FastingBS
* RestingECG
* MaxHR
* ExerciseAngina
* Oldpeak
* ST_Slope

---

## 🧠 Modèle de Machine Learning

* Modèle entraîné en amont puis sauvegardé dans : `model.pkl`
* Chargement du modèle via **joblib**
* Le modèle prend en entrée les variables numériques et catégorielles **encodées** dans un ordre précis

⚠️ L’ordre des features est **critique** pour garantir des prédictions correctes.

---

## 🖥️ Fonctionnalités de l’application

### 🏠 Accueil

* Présentation du projet
* Contexte : prédiction médicale & détection de biais

### 📊 Exploration des données

* Indicateurs clés :

  * nombre de lignes
  * nombre de colonnes
  * valeurs manquantes
  * taux de maladies cardiaques
* Aperçu du dataset
* Visualisations interactives :

  * distribution de la variable cible
  * distribution de l’âge
  * matrice de corrélation des variables numériques

### ⚠️ Détection de biais

* Analyse des biais selon :

  * le **genre**
  * les **groupes d’âge** (Jeune / Adulte / Senior)
* Visualisations comparatives
* Interprétation des résultats et mise en garde sur les impacts des biais dans les décisions automatisées

### 🤖 Prédiction

* Saisie interactive des informations d’un patient
* Encodage manuel des variables catégorielles
* Prédiction du risque cardiaque :

  * ✅ Risque faible
  * ⚠️ Risque élevé

---

## 🛠️ Technologies utilisées

* **Python**
* **Streamlit** (interface web)
* **Pandas / NumPy** (manipulation de données)
* **Matplotlib / Seaborn** (visualisations statiques)
* **Plotly** (visualisations interactives)
* **Joblib** (chargement du modèle)

---

## ▶️ Lancer l’application

1. Installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Vérifier la présence des fichiers :

* `app.py`
* `heart.csv`
* `model.pkl`

3. Lancer l’application Streamlit :

```bash
streamlit run app.py
```

---

## 📁 Structure du projet

```
├── app.py            # Application Streamlit
├── heart.csv         # Dataset médical
├── model.pkl         # Modèle de Machine Learning entraîné
├── README.md         # Documentation du projet
```

---

## ⚠️ Avertissement

Ce projet est **pédagogique**.
Les prédictions fournies par l’application **ne doivent en aucun cas être utilisées à des fins médicales réelles**.

---

🌐 Déploiement
Application déployée sur Streamlit Cloud : https://heart-failure-project.streamlit.app/


## 👩‍💻 Autrice

Projet réalisé dans le cadre d’un parcours en **Intelligence Artificielle & Management**, axé sur l’éthique, la détection de biais et la prise de décision automatisée, par Sarah OUALI.


