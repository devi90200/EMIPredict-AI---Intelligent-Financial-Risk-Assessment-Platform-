EMIPredict AI - Intelligent Financial Risk Assessment Platform:

-> Overview:
       
       EMIPredict AI is a Machine Learning-powered FinTech platform** designed to assess financial risk and predict EMI eligibility and affordability in real time.  

       It integrates Classification (Eligibility) and Regression (Max EMI Amount) models within a user-friendly Streamlit dashboard.

-> Features:

          -✅ Dual ML Problems — Classification & Regression  
          -📈 EMI Eligibility Prediction (Low Risk / High Risk / Not Eligible)  
          -💸 Maximum EMI Amount Prediction using Regression  
          -⚙️ MLflow Integration for Experiment Tracking  
          -🧠 Models: Logistic Regression, Random Forest, XGBoost  
          -🌐 Interactive Streamlit Web Application  
          -🧹 Data Cleaning, Feature Engineering, and Train-Test Splits  
          -📂 Model Saving & Loading with Joblib  
          -☁️ Streamlit Cloud / Local Deployment Ready  

-> Machine Learning Approach:

   **1️⃣ Classification (EMI Eligibility)**
   **Models Used:**
          - Logistic Regression (baseline)
          - Random Forest Classifier
          - XGBoost Classifier

**Metrics:** Accuracy, F1-score, Precision, Recall  

**Output Labels:**
- `Eligible`
- `High_Risk`
- `Not_Eligible`



     **2️⃣ Regression (Maximum EMI Amount)**
     **Models Used:**
          - Linear Regression
          - Random Forest Regressor
          - XGBoost Regressor

**Metrics:** RMSE, MAE, R², MAPE  

**Output:** Maximum EMI amount (₹)


-> Tech Stack:

     - Language: Python 3.11+
     - Libraries: scikit-learn, XGBoost, imbalanced-learn, pandas, numpy
     - Visualization: matplotlib, seaborn
     - App Framework: Streamlit
     - Experiment Tracking: MLflow
     - Model Storage: joblib

-> Project Structure:

EMII_AI/
│
├── data/
│ └── emi_prediction_cleaned.csv
| └── data_quaity_report.csv
|── mlruns
├── models/
│ ├── Classification_model.pkl
│ ├── Regression_model.pkl
├── ml.ipynb
├── train_test/
├── apps.py ← Streamlit app
├── requirements.txt
└── README.md
