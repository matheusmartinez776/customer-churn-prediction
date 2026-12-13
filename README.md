# Customer Churn Prediction

AI-assisted educational machine learning portfolio project predicting the binary churn label in the IBM Telco Customer Churn sample dataset.

## Dataset
[IBM sample repository](https://github.com/IBM/telco-customer-churn-on-icp4d). Expected 7,043 customers and 21 columns. This is a demonstration dataset, not verified operational customer records. Raw data is not committed.

## Method
- Exclude customer ID and target from predictors; convert blank TotalCharges to missing.
- Stratified 80/20 holdout split (seed 42).
- Fit imputation, scaling and one-hot encoding inside each training fold to avoid preprocessing leakage.
- Compare dummy baseline, logistic regression and random forest with five-fold stratified training-only ROC-AUC.
- Select by mean CV ROC-AUC, refit on training data and evaluate once on the held-out test set at threshold 0.5.
- Report ROC-AUC, average precision, precision, recall, F1, accuracy and confusion matrix. Contract churn rates are descriptive, not causal.

## Run
```sh
pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py data/telco.csv
```
Outputs include metrics JSON, four PNG charts, contract rates CSV and fitted pipeline. Load joblib files only from trusted sources.

## Limitations
Random holdout is not temporal validation. Feature availability at a real prediction date is unverified. No causal retention uplift, fairness assessment, calibration or deployment readiness is claimed. Threshold 0.5 is illustrative, not optimized for business costs.

## Results
Pending verified CI execution.
