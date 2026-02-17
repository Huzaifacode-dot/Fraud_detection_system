import plotly.graph_objects as go
import os
import streamlit as st
import numpy as np
import joblib
import pandas as pd
import random
import matplotlib.pyplot as plt

# ================================
# THEME TOGGLE
# ================================
if "theme" not in st.session_state:
    st.session_state.theme = "dark"

mode = st.sidebar.checkbox("🌙 Dark Mode", value=True)

if mode:
    st.session_state.theme = "dark"
else:
    st.session_state.theme = "light"

if st.session_state.theme == "dark":
    st.markdown("""
        <style>
        .stApp {
            background-color: #0E1117;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
        <style>
        .stApp {
            background-color: white;
            color: black;
        }
        </style>
    """, unsafe_allow_html=True)

# ================================
# PAGE CONFIG
# ================================
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="💳",
    layout="centered"
)

# ================================
# LOAD MODEL
# ================================
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
model_path = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
model = joblib.load(model_path)

test_data = pd.read_csv(os.path.join(BASE_DIR, "data", "X_test.csv"))
test_labels = pd.read_csv(os.path.join(BASE_DIR, "data", "y_test.csv"))

# ================================
# SIDEBAR
# ================================
st.sidebar.title("💳 Fraud Detection ML")
st.sidebar.write("Built by Huzaifa 🚀")
st.sidebar.write("Model: Random Forest")
st.sidebar.write("Threshold = 0.3")

# ================================
# TITLE
# ================================
st.title("💳 Credit Card Fraud Detection Dashboard")
st.write("Predict whether a transaction is fraudulent using Machine Learning.")

st.markdown("---")

# ================================
# CHART FUNCTION
# ================================
def show_probability_chart(prob):

    st.subheader("📊 Fraud Risk Gauge")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={'suffix': "%"},
        title={'text': "Fraud Risk Level"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "red" if prob > 0.3 else "green"},
            'steps': [
                {'range': [0, 30], 'color': "green"},
                {'range': [30, 70], 'color': "orange"},
                {'range': [70, 100], 'color': "red"},
            ],
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

# ================================
# MANUAL INPUT
# ================================
st.subheader("🔹 Manual Transaction Input")

col1, col2 = st.columns(2)

with col1:
    time = st.number_input("Transaction Time", value=0.0)

with col2:
    amount = st.number_input("Transaction Amount", value=0.0)

features = [0.0]*28

if st.button("Check Fraud Manually"):

    data = np.array([[time] + features + [amount]])
    prob = model.predict_proba(data)[0][1]

    st.metric("Fraud Probability", f"{prob:.2f}")
    show_probability_chart(prob)

    if prob > 0.3:
        st.error("⚠️ High Fraud Risk Detected")
    else:
        st.success("✅ Transaction Looks Normal")

st.markdown("---")

# ================================
# RANDOM TEST
# ================================
st.subheader("🔹 Test Using Real Dataset Transaction")

if st.button("Load Random Test Transaction"):

    idx = random.randint(0, len(test_data)-1)

    row = test_data.iloc[idx]
    actual = int(test_labels.iloc[idx].values[0])

    st.write(f"📌 Test Row Index: {idx}")
    st.write(f"📌 Actual Label: {'Fraud' if actual==1 else 'Normal'}")

    time = row["Time"]
    amount = row["Amount"]
    features = [row[f"V{i}"] for i in range(1,29)]

    data = np.array([[time] + features + [amount]])
    prob = model.predict_proba(data)[0][1]

    st.metric("Fraud Probability", f"{prob:.2f}")
    show_probability_chart(prob)

    if prob > 0.3:
        st.error("⚠️ Model Prediction: Fraud")
    else:
        st.success("✅ Model Prediction: Normal")

st.markdown("---")
st.caption("Built using Streamlit • Random Forest • Fraud Dataset")
