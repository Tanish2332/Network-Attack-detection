# src/train_models.py

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# ====================
# 1. Load Dataset
# ====================
print("📂 Loading dataset...")
df1 = pd.read_csv("DataSet-1.csv")
df2 = pd.read_csv("DataSet-2.csv")
df = pd.concat([df1, df2], ignore_index=True)

Y = df["attack_cat"]
X = df.drop(
    columns=["id", "attack_cat", "label", "stcpb", "dtcpb", "response_body_len"],
    errors="ignore"
)

# Train/Test Split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# ====================
# 2. Preprocessing
# ====================
print("⚙️ Preprocessing data...")

# Categorical & Numerical split
cat_cols = X_train.select_dtypes(include=["object"]).columns
num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns


# Handle missing values
X_train = X_train.replace("-", np.nan).fillna(0)
X_test = X_test.replace("-", np.nan).fillna(0)

# OneHotEncoding for categorical
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cat = ohe.fit_transform(X_train[cat_cols].astype(str))
X_test_cat = ohe.transform(X_test[cat_cols].astype(str))

# StandardScaler for numeric
scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[num_cols])
X_test_num = scaler.transform(X_test[num_cols])

# Combine categorical + numeric
X_train_final = np.hstack([X_train_cat, X_train_num])
X_test_final = np.hstack([X_test_cat, X_test_num])

# ====================
# 3. Encode Target for XGBoost
# ====================
le = LabelEncoder()
Y_train_enc = le.fit_transform(Y_train)
Y_test_enc = le.transform(Y_test)

# ====================
# 4. Models
# ====================
models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),
    "XGBoost": XGBClassifier(
        objective="multi:softmax",
        num_class=len(le.classes_),
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss"
    ),
}

# Folder for saving models
os.makedirs("models", exist_ok=True)

# ====================
# 5. Train & Evaluate
# ====================
results = {}

for name, model in models.items():
    print(f"\n🔹 Training {name}...")

    if name == "XGBoost":
        model.fit(X_train_final, Y_train_enc)
        y_pred_enc = model.predict(X_test_final)
        y_pred = le.inverse_transform(y_pred_enc)
    else:
        model.fit(X_train_final, Y_train)
        y_pred = model.predict(X_test_final)

    # Metrics
    acc = accuracy_score(Y_test, y_pred)
    prec = precision_score(Y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(Y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(Y_test, y_pred, average="weighted")

    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", classification_report(Y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(Y_test, y_pred))

    # Save model
    with open(f"models/{name}.pkl", "wb") as f:
        pickle.dump(model, f)

    print(f"✅ {name} model saved in models/{name}.pkl")

    # Save results
    results[name] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
    }

# ====================
# 6. Save Encoders & Results
# ====================
with open("models/ohe.pkl", "wb") as f:
    pickle.dump(ohe, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# 🔹 Save categorical & numerical column names separately
with open("models/cat_cols.pkl", "wb") as f:
    pickle.dump(list(cat_cols), f)

with open("models/num_cols.pkl", "wb") as f:
    pickle.dump(list(num_cols), f)

with open("models/train_results.pkl", "wb") as f:
    pickle.dump(results, f)

print("\n✅ Preprocessors, LabelEncoder, Column Lists saved in models/ folder")
print("📊 Training complete. Results saved in models/train_results.pkl")
