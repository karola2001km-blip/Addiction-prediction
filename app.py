import streamlit as st
import pandas as pd
import numpy as np
import kagglehub
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

st.set_page_config(page_title="Smartphone Addiction Prediction")

st.title("Smartphone Addiction Level Prediction")

st.write(
"""
AI model predicting **smartphone addiction level**
(None / Mild / Moderate / Severe)
based on usage patterns.
"""
)

# =============================
# DATASET DOWNLOAD
# =============================

@st.cache_data
def load_data():

    path = kagglehub.dataset_download(
        "jayjoshi37/smartphone-usage-and-addiction-prediction"
    )

    files = os.listdir(path)

    csv_file = [f for f in files if f.endswith(".csv")][0]

    data = pd.read_csv(os.path.join(path, csv_file))

    return data


data = load_data()

st.header("Dataset Preview")

st.dataframe(data.head())

# =============================
# TARGET
# =============================

target = "addiction_level"

# =============================
# ENCODE TARGET
# =============================

le = LabelEncoder()

data[target] = le.fit_transform(data[target])

# =============================
# FEATURES
# =============================

X = data.drop(target, axis=1)
y = data[target]

# encode categorical features
X = pd.get_dummies(X)

# =============================
# SPLIT
# =============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# MODELS
# =============================

models = {}

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
models["Logistic Regression"] = lr

rf = RandomForestClassifier(n_estimators=200)
rf.fit(X_train, y_train)
models["Random Forest"] = rf

xgb = XGBClassifier()
xgb.fit(X_train, y_train)
models["XGBoost"] = xgb

# =============================
# MODEL EVALUATION
# =============================

st.header("Model Comparison")

results = []

for name, model in models.items():

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    results.append({
        "Model": name,
        "Accuracy": acc
    })

results_df = pd.DataFrame(results)

st.dataframe(results_df)

# =============================
# CONFUSION MATRIX
# =============================

st.header("Confusion Matrix")

selected_model = st.selectbox(
    "Choose model",
    list(models.keys())
)

model = models[selected_model]

preds = model.predict(X_test)

cm = confusion_matrix(y_test, preds)

fig = plt.figure()

sns.heatmap(cm, annot=True, fmt="d")

st.pyplot(fig)

# =============================
# FEATURE IMPORTANCE
# =============================

if selected_model == "Random Forest":

    st.header("Feature Importance")

    importance = model.feature_importances_

    features = X.columns

    imp_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    })

    imp_df = imp_df.sort_values(
        by="Importance",
        ascending=False
    )

    fig2 = plt.figure()

    sns.barplot(
        x="Importance",
        y="Feature",
        data=imp_df.head(10)
    )

    st.pyplot(fig2)

# =============================
# PREDICTION
# =============================

st.header("Predict Addiction Level")

user_input = {}

for col in X.columns:

    val = st.number_input(col, value=0.0)

    user_input[col] = val

input_df = pd.DataFrame([user_input])

if st.button("Predict"):

    prediction = model.predict(input_df)

    level = le.inverse_transform(prediction)

    st.success(f"Predicted Addiction Level: {level[0]}")
