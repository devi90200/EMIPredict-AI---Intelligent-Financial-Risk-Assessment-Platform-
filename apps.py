import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ==========================================
# 🔹 Paths
# ==========================================
DATA_PATH = r"C:\Users\Lenovo\Desktop\EMII_AI\data\emi_prediction_cleaned.csv"
MODEL_DIR = r"C:\Users\Lenovo\Desktop\EMII_AI\models"

CLASS_MODEL_PATH = os.path.join(MODEL_DIR, "Classification_model.pkl")
REG_MODEL_PATH = os.path.join(MODEL_DIR, "Regression_model.pkl")

# ==========================================
# 🔹 Load Models
# ==========================================
classification_model = joblib.load(r'C:\Users\Lenovo\Desktop\emii_ai\models\Classification_model.pkl')
regression_model = joblib.load(r'C:\Users\Lenovo\Desktop\emii_ai\models\Regression_model.pkl')

# ==========================================
# 🔹 Infer Feature Columns from CSV
# ==========================================
df = pd.read_csv(r'C:\Users\Lenovo\Desktop\emii_ai\data\emi_prediction_cleaned.csv')
target_cols = ["emi_eligibility", "max_monthly_emi"]

if not all(col in df.columns for col in target_cols):
    raise ValueError("❌ Target columns not found in dataset.")

# All features except targets
feature_cols = [c for c in df.columns if c not in target_cols]
# ======================================
# 🎨 Streamlit UI
# ======================================
st.set_page_config(page_title="EMI Predict AI", layout="centered")
st.title("💰 EMI Predict AI Dashboard")

# Initialize eligibility flag once
if "eligible" not in st.session_state:
    st.session_state["eligible"] = False

tab1, tab2 = st.tabs(["📊 EMI Eligibility (Classification)", "📈 EMI Amount (Regression)"])

# ======================================
# 🧠 TAB 1: Classification
# ======================================
with tab1:
    st.header("🧠 EMI Eligibility Classification")

    income = st.number_input("Monthly Income (₹)", value=50000, min_value=1000, key="cls_income")
    age = st.number_input("Age", value=30, min_value=18, key="cls_age")
    credit_score = st.number_input("Credit Score", value=700, min_value=300, max_value=900, key="cls_credit")
    existing_loans = st.number_input("Existing Loans (Count)", value=0, min_value=0, key="cls_loans")
    total_debt = st.number_input("Total Outstanding Debt (₹)", value=100000, min_value=0, key="cls_debt")
    employment_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Other"], key="cls_emp")
    emp_encoded = {"Salaried": 0, "Self-Employed": 1, "Other": 2}[employment_type]

    # Manual DTI input
    dti = st.number_input("📉 Debt-to-Income Ratio (DTI)", value=0.4, min_value=0.0, max_value=2.0, step=0.01, key="cls_dti")

    user_inputs = {
        "income": income,
        "age": age,
        "credit_score": credit_score,
        "existing_loans": existing_loans,
        "employment_type": emp_encoded,
        "debt_to_income": dti
    }

    input_row_cls = {col: user_inputs.get(col, 0) for col in feature_cols}
    input_df_class = pd.DataFrame([input_row_cls])[feature_cols]

    # Predict
    if st.button("🔍 Check Eligibility", key="cls_predict"):
        try:
            # Apply manual rules
            if credit_score < 700:
                st.error("❌ Not Eligible — Credit Score too low (<700).")
                st.session_state["eligible"] = False
            elif dti > 0.6:
                st.warning("⚠️ High Risk — Debt-to-Income ratio too high (>0.6).")
                st.session_state["eligible"] = False
            else:
                pred = classification_model.predict(input_df_class)[0]
                pred_label = (
                    "eligible"
                    if (isinstance(pred, (int, np.int64)) and pred == 1)
                    else str(pred).lower()
                )

                if pred_label in ["eligible", "low_risk"]:
                    st.success("✅ Eligible for EMI — Low Risk Customer.")
                    st.session_state["eligible"] = True
                else:
                    st.error("❌ Not Eligible for EMI.")
                    st.session_state["eligible"] = False

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.session_state["eligible"] = False

# ======================================
# 💸 TAB 2: Regression
# ======================================
with tab2:
    st.header("📈 EMI Amount Prediction")

    # Check eligibility first
    if not st.session_state.get("eligible", False):
        st.info("ℹ️ Please complete the eligibility check first in Tab 1. Only eligible users can estimate EMI amount.")
    else:
        st.success("✅ You are eligible! Proceed to estimate your EMI amount.")

        loan_amount = st.number_input("Desired Loan Amount (₹)", value=500000, min_value=10000, key="reg_loan")
        tenure = st.number_input("Loan Tenure (Months)", value=36, min_value=6, max_value=240, key="reg_tenure")
        income_reg = st.number_input("Monthly Income (₹)", value=50000, min_value=1000, key="reg_income")
        credit_score_reg = st.number_input("Credit Score", value=700, min_value=300, max_value=900, key="reg_credit")
        dti_reg = st.number_input("Debt-to-Income Ratio", value=0.4, min_value=0.0, max_value=2.0, step=0.01, key="reg_dti")

        # Build full feature row to match model training columns
        input_data = {col: 0 for col in feature_cols}  # initialize all expected columns with 0
        input_data.update({
            "income": income_reg,
            "credit_score": credit_score_reg,
            "loan_amount": loan_amount,
            "tenure": tenure,
            "debt_to_income": dti_reg
        })

        input_df_reg = pd.DataFrame([input_data])[feature_cols]

        if st.button("💰 Predict EMI Amount", key="reg_predict"):
            try:
                pred_emi = regression_model.predict(input_df_reg)[0]
                st.success(f"💸 Estimated Monthly EMI: ₹{pred_emi:,.2f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")