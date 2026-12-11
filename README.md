# Fraud Watch -- Debit Card Fraud Detection

Fraud Watch is a machine-learning project that predicts whether a
debit-card transaction may be fraudulent. It uses Logistic Regression
and provides a Streamlit interface for entering transaction details and
viewing a fraud score.

## Project structure

``` text
fraud detection/
├── Data/
│   ├── original/
│   └── refined/
├── models/
│   ├── fraud_model_baseline.pkl
│   ├── fraud_model_improved.pkl
│   └── fraud_model_final.pkl
├── notebook/
│   ├── 01_fraud_detection_baseline.ipynb
│   ├── 02_fraud_detection_improved.ipynb
│   └── 03_fraud_detection_final.ipynb
├── app.py
├── README.md
└── requirements.txt
```

## Model development

The project contains three model stages:

  -------------------------------------------------------------------------
  Component         Baseline          Improved           Final
  ----------------- ----------------- ------------------ ------------------
  Algorithm         Logistic          Logistic           Logistic
                    Regression        Regression         Regression

  Input features    4 basic           8 transaction and  Same 8 features
                    transaction       behavioural        
                    features          features           

  Feature           Basic transaction Customer           Same behavioural
  engineering       information       transaction        features
                                      behaviour          

  Class imbalance   Original approach Balanced class     Balanced class
                                      weights            weights

  Threshold         Original approach Validation-based   Validation-based
  selection                           recall             recall
                                      optimisation       optimisation

  Hyperparameter    No additional     Fixed `C = 1.0`    `C` selected using
  tuning            tuning                               validation PR-AUC
  -------------------------------------------------------------------------

### Feature set

The Baseline model uses four transaction features:

-   Transaction amount
-   Payment method
-   Merchant Category Code (MCC)
-   Transaction hour

The Improved and Final models add customer behavioural features:

-   Previous transaction count
-   Customer's previous average transaction amount
-   Amount deviation from the customer's previous average
-   Amount ratio to the customer's previous average

## Model evaluation

The following are the recorded held-out test results for the Improved
and Final models, and the previously recorded Baseline results.

  Metric            Baseline   Improved          Final
  ----------- -------------- ---------- --------------
  PR-AUC            0.096745   0.541351   **0.544523**
  ROC-AUC           0.645157   0.926885   **0.927014**
  Precision            9.49%   14.9869%   **14.9897%**
  Recall              40.23%   90.3601%   **90.3601%**
  F1-score      Not recorded   0.257097   **0.257138**

**Evaluation note:** The Baseline results were recorded using an earlier
evaluation setup. They should be treated as indicative and not as a
strictly controlled comparison with Improved and Final. Improved and
Final use the same split and evaluation approach, so their results are
directly comparable.

The Improved and Final models use a 15% minimum precision constraint
when selecting the classification threshold on validation data. This is
a project-specific operating constraint, not a universal industry
standard.

The Final model has a modest PR-AUC improvement over Improved. Recall is
unchanged. The Final model should therefore be described as a tuned
refinement, not a major performance improvement.

## Installation

Open a terminal in the project root folder.

Install the dependencies listed in `requirements.txt`:

``` powershell
python -m pip install -r requirements.txt
```

If Streamlit is not included in the requirements file, install it with:

``` powershell
python -m pip install streamlit
```

## Run the notebooks

Open Jupyter Notebook from the project root:

``` powershell
python -m notebook
```

Open the `notebook` folder and run the notebooks in this order:

1.  `01_fraud_detection_baseline.ipynb`
2.  `02_fraud_detection_improved.ipynb`
3.  `03_fraud_detection_final.ipynb`

The Improved and Final notebooks read the refined data from
`Data/refined` and save their model artifacts in the root `models`
folder.

Expected refined data files:

-   `train_fraud_labels.csv`
-   `transactions_data.csv`
-   `mcc_codes.csv`
-   `users_data.csv`

## Run Fraud Watch

Make sure the trained Final model exists:

``` text
models/fraud_model_final.pkl
```

Start the Streamlit application from the project root:

``` powershell
python -m streamlit run app.py
```

The application loads `fraud_model_final.pkl`, uses the threshold stored
in the model artifact, and displays the fraud score and prediction.

## Important considerations

-   The application input features and their names must match the
    features used to train the selected model.
-   The selected threshold is used to convert the model's fraud
    probability into a fraud/genuine prediction.
-   A high recall means the model identifies many fraud cases, but the
    current operating point also produces a substantial number of false
    alerts.
-   This project is an educational fraud-detection demonstration. Model
    predictions should not be treated as definitive proof of fraud or
    used as the sole basis for real financial decisions.
