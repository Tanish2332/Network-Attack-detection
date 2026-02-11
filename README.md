# 🛡️ Intrusion Detection System (IDS) using Machine Learning

This project implements an **Intrusion Detection System (IDS)** using machine learning models.  
It classifies network traffic as **Normal** or one of multiple **Attack types**, based on features extracted from traffic logs.  

---

## 🚀 Features

- 📂 **Datasets**: Two network traffic datasets combined (`DataSet-1.csv`, `DataSet-2.csv`)
- 🛠 **Data Preprocessing**:
  - Handle missing values
  - Encode categorical features (OneHotEncoder)
  - Scale numerical features (StandardScaler)
- 🤖 **Models Implemented**:
  - Logistic Regression
  - Random Forest
  - XGBoost
- 📊 **Evaluation Metrics**:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Confusion Matrix
  - ROC-AUC
- 🌐 **Streamlit Web Interface**:
  - Interactive input form
  - Real-time prediction of attack type
  - Description and recommended actions for each attack

---

## ⚙️ Installation

1. Clone the repository or download the project folder  
2. Install dependencies
3. Train the models
