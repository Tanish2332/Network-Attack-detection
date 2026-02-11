import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ======================
# Clean Data Function
# ======================
def clean_data(df):
    """
    Missing values handle karo aur 'attack_cat' agar present hai to hata do
    """
    df = df.replace('-', np.nan)

    if "attack_cat" in df.columns:
        df = df.drop(columns=["attack_cat"])

    # fillna num + cat
    num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        df[col] = df[col].fillna("Unknown")

    return df


# ======================
# Fit & Save Preprocessors (Training time)
# ======================
def fit_and_save(X_train, X_test):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()

    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    num_cols = X_train.select_dtypes(include=['int64','float64']).columns.tolist()

    # categorical encoding
    X_train_cat = ohe.fit_transform(X_train[cat_cols].astype(str))
    X_test_cat = ohe.transform(X_test[cat_cols].astype(str))

    # numerical scaling
    X_train_num = scaler.fit_transform(X_train[num_cols])
    X_test_num = scaler.transform(X_test[num_cols])

    # combine
    X_train_final = np.hstack([X_train_cat, X_train_num])
    X_test_final = np.hstack([X_test_cat, X_test_num])

    # save preprocess objects
    with open("models/ohe.pkl", "wb") as f:
        pickle.dump(ohe, f)

    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open("models/columns.pkl", "wb") as f:
        pickle.dump({"cat_cols": cat_cols, "num_cols": num_cols}, f)

    print("✅ Preprocessors saved in models/")

    return X_train_final, X_test_final


# ======================
# Load Preprocessors (Prediction time)
# ======================
def load_preprocessors():
    with open("models/ohe.pkl", "rb") as f:
        ohe = pickle.load(f)

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("models/columns.pkl", "rb") as f:
        cols = pickle.load(f)
        cat_cols = cols["cat_cols"]
        num_cols = cols["num_cols"]

    return ohe, scaler, cat_cols, num_cols
