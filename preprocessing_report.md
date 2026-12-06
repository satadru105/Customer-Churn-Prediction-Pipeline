# Customer Churn Data Preprocessing & Pipeline Report

## 1. Project Overview
This project builds an automated, leak-free data preprocessing and feature engineering pipeline for predicting telecom customer churn (`N = 500`, positive churn rate = `10.6%`).

## 2. Setup Instructions
1. Clone the repository and navigate to the project root.
2. Create a virtual environment: `python -m venv venv && source venv/bin/activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Run `jupyter notebook churn_prediction_pipeline.ipynb` and execute all cells.

## 3. Preprocessing Rationale & Architecture
- **Data Splitting:** Performed an 80/20 stratified train-test split (`random_state=42`) prior to fitting transformers to prevent data leakage and preserve the 10.6% minority class ratio.
- **Outlier Audit:** Evaluated `Tenure`, `MonthlyCharges`, and `TotalCharges` via IQR ($1.5 \times \text{IQR}$) and Z-score ($|Z| > 3$). Zero raw outliers were detected.
- **Encoding Strategy (3 Techniques):**
  1. *Ordinal Encoding:* Applied to `Contract` (`Month-to-month` < `One year` < `Two year`) and `TenureGroup` to preserve monotonic commitment order.
  2. *One-Hot Encoding (`drop='first'`):* Applied to nominal `PaymentMethod` and `PaperlessBilling` to prevent spurious ordinal relationships and multicollinearity.
  3. *Binary / Label Encoding:* Applied `LabelEncoder` during EDA and binary `0/1` encoding for `SeniorCitizen`, `IsHighValue`, and `AutoPayRisk`.
- **Scaling Strategy (2 Techniques):**
  1. *StandardScaler:* Applied to continuous monetary and duration features (`Tenure`, `MonthlyCharges`, `TotalCharges`, `CLV_Estimate`, `AvgMonthlySpend`, `ChargeDiscrepancy`) to center distributions at $\mu = 0, \sigma = 1$.
  2. *MinMaxScaler:* Applied to `PaymentEfficiency` to compress ratio values onto a bounded $[0, 1]$ scale.

## 4. Testing & Validation Evidence
- End-to-end execution verified on unseen test data (`n = 100`), achieving **96.0% accuracy** and **0.9939 ROC-AUC**.
- All custom transformers inherit from `BaseEstimator` and `TransformerMixin`, ensuring full compatibility with Scikit-Learn cross-validation and grid search.