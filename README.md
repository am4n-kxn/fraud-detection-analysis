# Fraud Detection Analysis

This project looks at financial transaction data to figure out what separates fraudulent transactions from normal ones, and what a company could realistically do about it.

## Why This Matters

Fraud is a very small share of all transactions, so it's easy to build a model that looks accurate on paper but doesn't actually catch anything useful. I wanted to work through that problem properly instead of just chasing a good accuracy score.

## What I Did

**Data cleaning**
- Checked for missing values and duplicates
- Ran a correlation matrix to check for multicollinearity
- Found that the origin balance fields and destination balance fields were each highly correlated with each other, which mattered for feature selection later
- Dropped the ID columns since they don't carry predictive signal
- Encoded the transaction type and scaled the numeric features

**Handling class imbalance**
- Fraud cases were a tiny fraction of the data
- Used SMOTE to balance the training set so the model would actually learn to recognize fraud instead of ignoring it

**Modeling**
- Trained an XGBoost classifier
- Evaluated using a confusion matrix, precision and recall, and ROC-AUC
- Prioritized recall as the key metric, given the cost of missing real fraud

## What I Found

- Fraud shows up mostly in **TRANSFER** and **CASH_OUT** transactions
- A strong signal is an origin account balance getting drained to zero
- The destination balance fields didn't add much once the origin side features were already in the model

## Model Performance

| Metric | Result |
|---|---|
| ROC-AUC | ~0.999 |
| Recall (fraud class) | Strong |

## Recommendations

- Real time monitoring rules for TRANSFER and CASH_OUT transactions above certain thresholds
- Balance consistency checks for accounts being emptied out
- Velocity checks for repeated transactions in a short window
- Track fraud catch rate and false positive rate after rollout, and adjust from there

## Tools Used

Python, Pandas, NumPy, Seaborn, Matplotlib, Scikit-learn, XGBoost, imbalanced-learn

## Repository Contents

- `Fraud_Detection_Notebook.ipynb` — full analysis and modeling notebook
- `README.md` — this file

## How to Run

1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Open the notebook: `jupyter notebook Fraud_Detection_Notebook.ipynb`
