# src/predict.py

import pickle
import numpy as np
import pandas as pd
from src.preprocess import clean_data


# =============================
# Utility: Load Saved Objects
# =============================

def load_model(model_name):
    path = f"models/{model_name}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_label_encoder():
    path = "models/label_encoder.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def load_preprocessors():
    """
    Load OneHotEncoder, Scaler, cat_cols, num_cols
    """
    with open("models/ohe.pkl", "rb") as f:
        ohe = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/cat_cols.pkl", "rb") as f:
        cat_cols = pickle.load(f)
    with open("models/num_cols.pkl", "rb") as f:
        num_cols = pickle.load(f)

    return ohe, scaler, cat_cols, num_cols


# =============================
# Preprocessing Input
# =============================

def preprocess_input(input_dict):
    df = pd.DataFrame([input_dict])
    df = clean_data(df)

    # load preprocessors
    ohe, scaler, cat_cols, num_cols = load_preprocessors()

    # ensure all training columns exist
    for col in cat_cols:
        if col not in df.columns:
            df[col] = "Unknown"
    for col in num_cols:
        if col not in df.columns:
            df[col] = 0

    # reorder
    df = df[cat_cols + num_cols]

    # encode + scale
    X_cat = ohe.transform(df[cat_cols].astype(str))
    X_num = scaler.transform(df[num_cols])

    return np.hstack([X_cat, X_num])


# =============================
# Attack Dictionary
# =============================

attack_explanations = {
    "DoS": {
        "desc": "Denial of Service — attacker floods the system with requests.",
        "action": "Enable traffic filtering, update firewall rules, block suspicious IPs."
    },
    "Backdoor": {
        "desc": "Hidden entry point created to gain unauthorized access.",
        "action": "Run full system scan, remove backdoor, reset credentials."
    },
    "Exploits": {
        "desc": "Exploitation of software vulnerabilities.",
        "action": "Patch/update software, enable intrusion monitoring."
    },
    "Generic": {
        "desc": "Generic malware/virus detected.",
        "action": "Run antivirus scan and isolate infected files."
    },
    "Fuzzers": {
        "desc": "Random/malformed input sent to crash system.",
        "action": "Improve input validation and monitor error logs."
    },
    "Normal": {
        "desc": "Normal traffic detected.",
        "action": "No action required."
    },
    "Reconnaissance": {
        "desc": "Scanning/probing to gather system info.",
        "action": "Check IDS logs, block suspicious IP addresses."
    },
    "Shellcode": {
        "desc": "Malicious shellcode attempt.",
        "action": "Restrict code execution and review IDS alerts."
    },
    "Worms": {
        "desc": "Self-replicating malware spreading on network.",
        "action": "Isolate infected machines and clean the network."
    },
    "Analysis": {
        "desc": "Suspicious traffic for probing/testing.",
        "action": "Verify traffic source and block suspicious patterns."
    }
}


# =============================
# Prediction Function
# =============================

def predict_attack(input_dict, model_name="RandomForest"):
    """
    Predict attack type from user input
    """
    # load model + label encoder
    model = load_model(model_name)
    le = load_label_encoder()

    # preprocess input
    X_final = preprocess_input(input_dict)

    # predict
    pred = model.predict(X_final)[0]

    # XGBoost gives integer (encoded class), RandomForest gives string
    if model_name == "XGBoost":
        pred_label = le.inverse_transform([int(pred)])[0]
    else:
        pred_label = str(pred)

    # explanation + action
    attack_info = attack_explanations.get(
        pred_label,
        {"desc": "Unknown attack type.", "action": "Investigate manually."}
    )

    return {
        "attack": pred_label,
        "description": attack_info["desc"],
        "action": attack_info["action"]
    }
