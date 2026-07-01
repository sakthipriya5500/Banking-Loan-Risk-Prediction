import streamlit as st
import pandas as pd
import joblib

# Load model, scaler, and feature names
model = joblib.load("loan_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Loan Risk Prediction", layout="centered")

st.title("🏦 Banking Analytics")
st.subheader("Loan Risk Prediction using Logistic Regression")

# User Inputs
amount = st.number_input("Loan Amount (CZK)", min_value=0.0)
duration = st.number_input("Loan Duration (Months)", min_value=1)
payments = st.number_input("Monthly Payment (CZK)", min_value=0.0)
age = st.number_input("Customer Age", min_value=18, max_value=100)
unemployment = st.number_input("Unemployment Rate (%)", min_value=0.0)
crime = st.number_input("Crime Rate", min_value=0.0)
salary = st.number_input("Average Salary (CZK)", min_value=0.0)

account_type = st.selectbox(
    "Account Type",
    ["Salary account", "Savings account"]
)

if st.button("Predict Risk"):

    # Create input dictionary
    data = {
        "amount": amount,
        "duration": duration,
        "payments": payments,
        "age": age,
        "unemployment_rate_95": unemployment,
        "crimes_95": crime,
        "avg_salary_czk": salary,
        "Account_type_Salary account": 0,
        "Account_type_Savings account": 0
    }

    if account_type == "Salary account":
        data["Account_type_Salary account"] = 1
    else:
        data["Account_type_Savings account"] = 1

    df = pd.DataFrame([data])

    # Keep feature order exactly as used during training
    df = df[feature_columns]

    # Scale features
    df_scaled = scaler.transform(df)

    # Prediction
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]

    st.write("---")

    if prediction == 1:
        st.error("🔴 High Risk Customer")
    else:
        st.success("🟢 Low Risk Customer")

    st.write(f"**Low Risk Probability:** {probability[0]*100:.2f}%")
    st.write(f"**High Risk Probability:** {probability[1]*100:.2f}%")