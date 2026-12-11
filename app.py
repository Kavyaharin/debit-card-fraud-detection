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
def load_model_artifact():
    artifact = joblib.load(MODEL_PATH)

    # The Improved/Final notebooks save a dictionary containing the
    # fitted sklearn pipeline, selected threshold and feature contract.
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError(
            "The selected model file is not in the expected artifact format. "
            "Run 03_fraud_detection_final.ipynb and use its fraud_model_final.pkl."
        )

    model = artifact["model"]
    threshold = float(artifact["threshold"])
    features = artifact.get("features")

    if not features:
        raise ValueError("The saved model artifact does not contain its feature list.")

    return model, threshold, features, artifact


try:
    fraud_model, threshold, model_features, model_artifact = load_model_artifact()
except Exception as exc:
    st.error(f"Unable to load model: {exc}")
    st.stop()


st.subheader("Enter Transaction Details")

amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=100.0,
    step=10.0
)

use_chip = st.selectbox(
    "Payment Method",
    [
        "Swipe Transaction",
        "Chip Transaction",
        "Online Transaction"
    ]
)

mcc = st.number_input(
    "Merchant Category Code (MCC)",
    min_value=0,
    value=5411,
    step=1
)

transaction_hour = st.slider(
    "Transaction Hour",
    min_value=0,
    max_value=23,
    value=14
)

st.subheader("Customer Transaction History")

customer_prior_txn_count = st.number_input(
    "Previous Transaction Count",
    min_value=0,
    value=0,
    step=1
)

customer_prior_avg_amount = st.number_input(
    "Previous Average Transaction Amount",
    min_value=0.0,
    value=0.0,
    step=10.0
)

if customer_prior_txn_count == 0 or customer_prior_avg_amount <= 0:
    customer_prior_avg_amount_model = float("nan")
    customer_amount_deviation = float("nan")
    customer_amount_ratio = float("nan")
else:
    customer_prior_avg_amount_model = float(customer_prior_avg_amount)
    customer_amount_deviation = float(amount - customer_prior_avg_amount)
    customer_amount_ratio = float(amount / customer_prior_avg_amount)


if st.button("Check Transaction"):
    # Column names and order match the training notebook's feature contract.
    transaction_values = {
        "amount": float(amount),
        "use_chip": str(use_chip),
        "mcc": str(int(mcc)),
        "transaction_hour": int(transaction_hour),
        "customer_prior_txn_count": int(customer_prior_txn_count),
        "customer_prior_avg_amount": customer_prior_avg_amount_model,
        "customer_amount_deviation": customer_amount_deviation,
        "customer_amount_ratio": customer_amount_ratio
    }

    missing_features = [name for name in model_features if name not in transaction_values]
    if missing_features:
        st.error(f"The app is missing model features: {missing_features}")
        st.stop()

    transaction = pd.DataFrame(
        [{name: transaction_values[name] for name in model_features}],
        columns=model_features
    )

    fraud_score = float(fraud_model.predict_proba(transaction)[0, 1])

    st.subheader("Prediction Result")
    if fraud_score >= threshold:
        st.error("⚠️ Potential Fraud Detected")
        st.warning("This transaction has been flagged for further review.")
    else:
        st.success("✅ Transaction Appears Genuine")
        st.info("The transaction is below the current fraud alert threshold.")

    st.metric("Fraud Score", f"{fraud_score:.2%}")
    st.caption(f"Classification threshold: {threshold:.2%}")
    st.progress(min(max(fraud_score, 0.0), 1.0))

    with st.expander("Features sent to model"):
        st.dataframe(transaction.T)


with st.expander("Model Information"):
    st.write("Algorithm: Logistic Regression")
    st.write(f"Features: {len(model_features)}")
    st.write("Payment method: Included")
    st.write("Class weighting: Balanced")
    st.write(f"Classification threshold: {threshold:.6f}")
    st.write("Model: fraud_model_final.pkl")
    if "selected_C" in model_artifact:
        st.write(f"Selected regularisation C: {model_artifact['selected_C']}")
