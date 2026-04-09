# ================================
# AI FRAUD DETECTION DASHBOARD    py -m streamlit run dashboard.py
# ================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="AI Fraud Detection System",
    layout="wide"
)

st.title("💳 AI-Powered Fraud Detection Dashboard")
st.markdown("### Ethical AI System with Explainability & Decision Engine")

# -------------------------------
# LOAD DATA & MODELS
# -------------------------------
@st.cache_data
def load_data():
    X_test = pd.read_csv("../data/processed/X_test.csv")
    return X_test

@st.cache_resource
def load_models():
    model = joblib.load("../models/fraud_model.pkl")
    top_features = joblib.load("../models/top_features.pkl")
    threshold = joblib.load("../models/adaptive_threshold.pkl")
    return model, top_features, threshold

@st.cache_data
def load_explanations():
    return pd.read_csv("../outputs/shap_explanations.csv")

X_test = load_data()
model, top_features, adaptive_threshold = load_models()
shap_df = load_explanations()

X_test = X_test[top_features]

# -------------------------------
# SIDEBAR (CONTROL PANEL)
# -------------------------------
st.sidebar.header("⚙️ Controls")

index = st.sidebar.slider(
    "Select Transaction Index",
    0,
    len(X_test) - 1,
    0
)

show_features = st.sidebar.checkbox("Show Raw Features")

# -------------------------------
# GET TRANSACTION
# -------------------------------
x = X_test.iloc[[index]]

# -------------------------------
# MODEL PREDICTION
# -------------------------------
prob = model.predict_proba(x)[:, 1][0]

# -------------------------------
# DECISION ENGINE
# -------------------------------
if prob >= adaptive_threshold + 0.2:
    decision = "REJECT"
    decision_label = "❌ REJECT"
    color = "red"
elif prob >= adaptive_threshold:
    decision = "REVIEW"
    decision_label = "⚠️ REVIEW"
    color = "orange"
else:
    decision = "APPROVE"
    decision_label = "✅ APPROVE"
    color = "green"

# -------------------------------
# MAIN DISPLAY
# -------------------------------
col1, col2, col3 = st.columns(3)

# Probability
with col1:
    st.metric("Fraud Probability", f"{prob:.2f}")

# Decision
with col2:
    st.markdown(
        f"<h3 style='color:{color}; text-align:center;'>{decision_label}</h3>",
        unsafe_allow_html=True
    )

# Risk Level
with col3:
    if prob > 0.8:
        st.error("HIGH RISK")
    elif prob > 0.5:
        st.warning("MEDIUM RISK")
    else:
        st.success("LOW RISK")

# -------------------------------
# EXPLANATION SECTION
# -------------------------------
st.subheader("🔍 Explanation (SHAP-based)")

try:
    explanation = shap_df.iloc[index]["explanation"]
    st.write(explanation)
except:
    st.warning("Explanation not available for this index")

# -------------------------------
# AI GENERATED REPORT
# -------------------------------
st.subheader("🧠 AI Generated Report")

if decision == "REJECT":
    st.error(
        "This transaction is highly likely to be fraudulent and has been blocked to prevent financial risk."
    )

elif decision == "REVIEW":
    st.warning(
        "This transaction shows suspicious patterns and requires manual verification."
    )

else:
    st.success(
        "This transaction appears safe with low fraud probability and has been approved."
    )

# -------------------------------
# BUSINESS INSIGHT
# -------------------------------
st.subheader("📊 Business Insight")

if decision == "REJECT":
    st.write("High-risk transaction detected. Immediate action recommended.")
elif decision == "REVIEW":
    st.write("Moderate-risk transaction. Human review suggested.")
else:
    st.write("Low-risk transaction. Smooth user experience maintained.")

# -------------------------------
# RAW FEATURES (OPTIONAL)
# -------------------------------
if show_features:
    st.subheader("📋 Transaction Features")
    st.dataframe(x)

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown(
    "Built with ❤️ using Machine Learning, SHAP Explainability, and Ethical AI principles."
)