# 💳 Credit Card Fraud Detection System

An end-to-end Machine Learning project to detect fraudulent credit-card transactions using imbalanced data techniques, model comparison, and an interactive Streamlit dashboard.

---

## 🚀 Project Overview

Fraud detection is a classic **imbalanced classification problem** where fraudulent transactions are extremely rare.

This project builds a robust ML pipeline to:

- Detect fraudulent transactions
- Handle extreme class imbalance
- Optimize precision–recall tradeoff
- Deploy a real-time fraud prediction dashboard

---

## 📊 Dataset

- Dataset: Credit Card Fraud Detection Dataset (Kaggle)
- Total Transactions: **284,807**
- Fraud Cases: **492 (~0.17%)**

Features:
- `Time`, `Amount`
- `V1 – V28` → PCA-transformed anonymized transaction features

---

## 🧠 Machine Learning Approach

### ✔ Data Processing
- Exploratory Data Analysis
- Feature Scaling
- Stratified Train/Test Split
- Class Imbalance Handling

### ✔ Models Tested
- Logistic Regression
- Random Forest Classifier

### ✔ Optimization
- Threshold tuning
- Precision–Recall balancing
- Feature Importance Analysis

---

## 📈 Final Model Performance

| Metric | Score |
|--------|-------|
| Precision | **0.93** |
| Recall | **0.80** |
| ROC-AUC | **0.95** |

The model achieves strong fraud detection while minimizing false alarms.

---

## 🖥️ Streamlit Dashboard

An interactive web app was built to:

- Predict fraud probability in real time
- Visualize fraud risk with charts & gauges
- Test model using real unseen test-set transactions
- Toggle light/dark mode UI

---

## 📂 Project Structure

fraud-detection-ml/
│
├── data/
├── notebooks/
├── app/
├── models/
├── README.md
└── requirements.txt


---

## ▶️ How to Run the Project

### 1️⃣ Clone Repo
```bash
git clone https://github.com/Huzaifacode-dot/Fraud_detection_system.git
cd fraud-detection-ml

2️⃣ Install Dependencies    
pip install -r requirements.txt

3️⃣ Run Streamlit App
streamlit run app/app.py

🎯 Key Learnings

Handling imbalanced datasets with SMOTE & class weighting

Importance of Precision vs Recall in fraud detection

Threshold tuning for business optimization

Model explainability using feature importance

Deploying ML models using Streamlit

📌 Future Improvements

SHAP explainability

Real-time API deployment

Model monitoring pipeline

Deep learning anomaly detection

👨‍💻 Author

Huzaifa Mohammed

Machine Learning Enthusiast | Data Science Learner
