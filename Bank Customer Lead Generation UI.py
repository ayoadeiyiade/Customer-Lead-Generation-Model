# streamlit_app.py

import streamlit as st
import pandas as pd
import joblib

# Load XGBoost model, scaler, and label encoders
xgb_model = joblib.load('Bankcl_model.pkl')
scaler = joblib.load('bankclscaler.pkl')
label_encoders = joblib.load('bankcl_label_encoders.pkl')

st.set_page_config(page_title="Bank Subscription Predictor", layout="centered")
st.title("🏦 Bank Subscription Prediction App")
st.markdown("Use this tool to predict if a customer will subscribe to a term deposit using the XGBoost model.")

# --- User Inputs ---
def user_input():
    age = st.slider("Age", 18, 95, 30)
    job = st.selectbox("Job", label_encoders['job'].classes_)
    marital = st.selectbox("Marital Status", label_encoders['marital'].classes_)
    education = st.selectbox("Education", label_encoders['education'].classes_)
    default = st.selectbox("Credit Default", label_encoders['default'].classes_)
    balance = st.number_input("Account Balance", -5000, 100000, 1000)
    housing = st.selectbox("Housing Loan", label_encoders['housing'].classes_)
    loan = st.selectbox("Personal Loan", label_encoders['loan'].classes_)
    contact = st.selectbox("Contact Type", label_encoders['contact'].classes_)
    day = st.slider("Last Contact Day", 1, 31, 15)
    month = st.selectbox("Last Contact Month", label_encoders['month'].classes_)
    campaign = st.slider("No. of Contacts During Campaign", 1, 50, 1)
    pdays = st.slider("Days Passed After Last Contact", -1, 999, 999)
    previous = st.slider("No. of Previous Contacts", 0, 100, 0)
    poutcome = st.selectbox("Previous Outcome", label_encoders['poutcome'].classes_)

    # Encode categorical
    input_dict = {
        'age': age,
        'job': label_encoders['job'].transform([job])[0],
        'marital': label_encoders['marital'].transform([marital])[0],
        'education': label_encoders['education'].transform([education])[0],
        'default': label_encoders['default'].transform([default])[0],
        'balance': balance,
        'housing': label_encoders['housing'].transform([housing])[0],
        'loan': label_encoders['loan'].transform([loan])[0],
        'contact': label_encoders['contact'].transform([contact])[0],
        'day': day,
        'month': label_encoders['month'].transform([month])[0],
        'campaign': campaign,
        'pdays': pdays,
        'previous': previous,
        'poutcome': label_encoders['poutcome'].transform([poutcome])[0],
    }

    return pd.DataFrame([input_dict])

input_df = user_input()
scaled_input = scaler.transform(input_df)

# --- Prediction ---
if st.button("Predict Subscription"):
    prediction = xgb_model.predict(scaled_input)
    st.success(f"✅ Prediction: {'Subscribed' if prediction[0] == 1 else 'Not Subscribed'}")
