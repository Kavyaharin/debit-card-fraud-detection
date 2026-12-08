import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "fraud_model_final.pkl"

st.set_page_config(page_title="Fraud Watch", page_icon="💳", layout="centered")
st.title("💳 Fraud Watch")
st.write("Debit Card Fraud Detection System")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    fraud_model = load_model()
except Exception as exc:
    st.error(f"Unable to load model: {exc}")
    st.stop()

st.subheader("Enter Transaction Details")

amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0, step=10.0)

use_chip = st.selectbox(
    "Payment Method",
    [
        "Swipe Transaction",
        "Chip Transaction",
        "Online Transaction"
    ]
)

mcc = st.number_input(
    "Merchant Category Code (MCC)", min_value=0, value=5411, step=1
)

transaction_hour = st.slider("Transaction Hour", min_value=0, max_value=23, value=14)

st.subheader("Customer Transaction History")
customer_prior_txn_count = st.number_input(
    "Previous Transaction Count", min_value=0, value=0, step=1
)
customer_prior_avg_amount = st.number_input(
    "Previous Average Transaction Amount", min_value=0.0, value=0.0, step=10.0
)

if customer_prior_txn_count == 0 or customer_prior_avg_amount <= 0:
    customer_prior_avg_amount_model = float("nan")
    customer_amount_deviation = float("nan")
    customer_amount_ratio_capped = float("nan")
else:
    customer_prior_avg_amount_model = float(customer_prior_avg_amount)
    customer_amount_deviation = amount - customer_prior_avg_amount
    ratio = amount / customer_prior_avg_amount
    customer_amount_ratio_capped = max(
        -3.425680666594987,
        min(ratio, 7.105047307273992)
    )

if st.button("Check Transaction"):
    transaction = pd.DataFrame([{
        "amount": float(amount),
        "use_chip": str(use_chip),
        "mcc": str(int(mcc)),
        "transaction_hour": int(transaction_hour),
        "customer_prior_txn_count": int(customer_prior_txn_count),
        "customer_prior_avg_amount": customer_prior_avg_amount_model,
        "customer_amount_deviation": customer_amount_deviation,
        "customer_amount_ratio_capped": customer_amount_ratio_capped
    }])

    fraud_score = float(fraud_model.predict_proba(transaction)[0][1])
    threshold = 0.60

    st.subheader("Prediction Result")
    if fraud_score >= threshold:
        st.error("⚠️ Potential Fraud Detected")
        st.warning("This transaction has been flagged for further review.")
    else:
        st.success("✅ Transaction Appears Genuine")
        st.info("The transaction is below the current fraud alert threshold.")

    st.metric("Fraud Score", f"{fraud_score:.2%}")
    st.caption(f"Classification threshold: {threshold:.0%}")
    st.progress(fraud_score)

    with st.expander("Features sent to model"):
        st.dataframe(transaction.T)

with st.expander("Model Information"):
    st.write("Algorithm: Logistic Regression")
    st.write("Features: 8")
    st.write("Payment method: Included")
    st.write("Class weighting: Balanced")
    st.write("Classification threshold: 0.80")
    st.write("Model: fraud_model_final.pkl")
