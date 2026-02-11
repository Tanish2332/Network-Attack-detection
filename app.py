# app.py

import streamlit as st
import pandas as pd
from src.predict import predict_attack

# ========================
# Streamlit App
# ========================
st.set_page_config(page_title="IDS - Intrusion Detection System", layout="centered")

st.title("🛡️ Intrusion Detection System (IDS)")
st.write("Machine Learning based IDS to detect **Normal traffic** or various **Attack types**.")

# ========================
# Sidebar
# ========================
st.sidebar.header("⚙️ Settings")
model_choice = st.sidebar.selectbox("Choose Model", ["RandomForest", "XGBoost"])

st.sidebar.info("Select a model for prediction. You trained both RandomForest and XGBoost.")

# ========================
# Input Form
# ========================
st.subheader("📥 Enter Network Traffic Features")

with st.form("user_input_form"):
    dur = st.number_input("Duration", value=1.2)
    proto = st.selectbox("Protocol", ["tcp", "udp", "icmp"])
    service = st.text_input("Service", value="http")
    state = st.text_input("State", value="FIN")
    spkts = st.number_input("Source Packets", value=10)
    dpkts = st.number_input("Destination Packets", value=8)
    sbytes = st.number_input("Source Bytes", value=500)
    dbytes = st.number_input("Destination Bytes", value=1200)
    rate = st.number_input("Rate", value=5)
    sttl = st.number_input("Source TTL", value=64)
    dttl = st.number_input("Destination TTL", value=64)
    sload = st.number_input("Source Load", value=0.1)
    dload = st.number_input("Destination Load", value=0.15)
    sloss = st.number_input("Source Loss", value=0)
    dloss = st.number_input("Destination Loss", value=0)

    # ✅ aur fields add kar le if needed (same as dataset)

    submitted = st.form_submit_button("🔮 Predict")

# ========================
# Prediction
# ========================
if submitted:
    user_input = {
        "dur": dur,
        "proto": proto,
        "service": service,
        "state": state,
        "spkts": spkts,
        "dpkts": dpkts,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "rate": rate,
        "sttl": sttl,
        "dttl": dttl,
        "sload": sload,
        "dload": dload,
        "sloss": sloss,
        "dloss": dloss,
    }

    try:
        prediction = predict_attack(user_input, model_name=model_choice)

        st.success("✅ Prediction Successful!")
        st.subheader("🔎 Result")
        st.write(f"**Attack Type:** {prediction['attack']}")
        st.write(f"**Description:** {prediction['description']}")
        st.write(f"**Recommended Action:** {prediction['action']}")

        # optional: show raw JSON
        with st.expander("📦 Raw Prediction JSON"):
            st.json(prediction)

    except Exception as e:
        st.error(f"❌ Error: {e}")
