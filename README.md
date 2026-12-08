# Debit Card Fraud Detection – Fraud Watch

## Project Overview

Fraud Watch is an educational machine-learning application that analyses debit card transaction details and estimates the probability that a transaction is fraudulent.

The application uses a trained Logistic Regression model and provides predictions through a Streamlit interface.

## Features

- Enter transaction amount, payment method, merchant category code (MCC), and transaction hour.
- Enter the customer's previous transaction count and average transaction amount.
- Calculate customer transaction behaviour features.
- Display the predicted fraud score.
- Flag transactions using a 60% classification threshold.
- Show the features submitted to the model.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit

## Machine Learning Model

- **Algorithm:** Logistic Regression
- **Class weighting:** Balanced
- **Input features:** 8

The model receives the following features:

1. `amount`
2. `use_chip`
3. `mcc`
4. `transaction_hour`
5. `customer_prior_txn_count`
6. `customer_prior_avg_amount`
7. `customer_amount_deviation`
8. `customer_amount_ratio_capped`

The application loads the trained model from:

```text
models/fraud_model_final.pkl
```

## Project Structure

```text
Fraud-Watch/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   └── fraud_model_final.pkl
└── notebooks/
    └── fraud_detection_final_leakage_corrected.ipynb
```

## Setup and Run

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the application

```bash
python -m streamlit run app.py
```

Streamlit will provide a local URL to open the Fraud Watch application in your browser.

## Prediction Interpretation

The application displays a fraud score between 0% and 100%.

- **60% or higher:** Potential fraud detected; the transaction is flagged for further review.
- **Below 60%:** The transaction is not flagged by the current threshold.

The fraud score is a model estimate and should not be treated as proof that a transaction is fraudulent or genuine.

## Disclaimer

This is an educational project using a synthetic dataset. It is not intended for production banking decisions or as a replacement for a bank's fraud investigation process.
