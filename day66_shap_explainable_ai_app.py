import streamlit as st
import pandas as pd
import shap
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer

# Streamlit title
st.title("💡 Explainable AI (SHAP) – Model Interpretability Demo")
st.write("""
Explore how SHAP (SHapley Additive exPlanations) helps explain machine learning model predictions.
""")

# Load dataset
@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    return df, data

df, data = load_data()

# Display dataset
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# Split dataset
X = df.drop("target", axis=1)
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
st.success("✅ Model trained successfully!")

# Model accuracy
accuracy = model.score(X_test, y_test)
st.write(f"🎯 Model Accuracy: **{accuracy * 100:.2f}%**")

# SHAP explanation
st.subheader("🧠 SHAP Model Explanation")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Select sample
index = st.slider("Select a sample to explain", 0, len(X_test) - 1, 0)
sample = X_test.iloc[[index]]

# Prediction
prediction = model.predict(sample)[0]
prediction_prob = model.predict_proba(sample)[0][prediction]

st.write(f"📌 Predicted Class: **{data.target_names[prediction]}** ({prediction_prob*100:.2f}% confidence)")

# SHAP Force plot
st.write("### 🔍 SHAP Force Plot")
shap.initjs()
fig, ax = plt.subplots()
shap.summary_plot(shap_values[1], X_test, show=False)
st.pyplot(fig)

# SHAP Feature Importance
st.write("### 📈 SHAP Feature Importance")
fig2, ax2 = plt.subplots()
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
st.pyplot(fig2)
