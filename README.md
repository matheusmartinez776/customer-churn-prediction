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
mkdir -p data
curl -fL 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv' -o data/telco.csv
pip install -r requirements.txt
pip check
python -m unittest discover -s tests -v
python train.py data/telco.csv
```
Outputs include metrics JSON, four PNG charts, contract rates CSV and fitted pipeline. Load joblib files only from trusted sources.

## Limitations
Random holdout is not temporal validation. Feature availability at a real prediction date is unverified. No causal retention uplift, fairness assessment, calibration or deployment readiness is claimed. Threshold 0.5 is illustrative, not optimized for business costs.

## Results
[![CI](https://github.com/matheusmartinez776/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/matheusmartinez776/customer-churn-prediction/actions/workflows/ci.yml)

[Verified run](https://github.com/matheusmartinez776/customer-churn-prediction/actions/runs/49047904806): all three tests passed, 7,043 rows processed (1,869 churn), 5,634 training and 1,409 test rows.

| Model | Training CV ROC-AUC |
|---|---:|
| Dummy | 0.5000 |
| Logistic regression | 0.8461 |
| Random forest | 0.8446 |

Logistic regression selected by training CV; the small difference does not establish statistical superiority.

| Held-out metric | Value |
|---|---:|
| ROC-AUC | 0.8419 |
| Average precision | 0.6334 |
| Accuracy | 0.8055 |
| Precision | 0.6572 |
| Recall | 0.5588 |
| F1 | 0.6040 |

At threshold 0.5: TN 926, FP 109, FN 165, TP 209. The model misses 44.12% of observed churn cases. Tune thresholds using training-only validation and business costs, not the held-out test set.

## Business insights

Observed churn by contract: monthly 42.71%, annual 11.27%, two-year 2.83%. Investigate retention campaigns for monthly contracts and test incentives experimentally. These associations do not establish causality. Predicted scores are not validated calibrated probabilities.

## Visualizations

Static SVGs derived from verified log values:

![model-comparison](docs/charts/model-comparison.svg)

![test-metrics](docs/charts/test-metrics.svg)

![confusion-matrix](docs/charts/confusion-matrix.svg)

![contract-churn](docs/charts/contract-churn.svg)

[Original seven output files](https://github.com/matheusmartinez776/customer-churn-prediction/actions/runs/49047904806/artifacts/16648032246) include ROC and precision-recall PNGs, confusion matrix and contract PNGs, metrics JSON, contract CSV and fitted model. Sign-in and retention apply. PNG existence was checked by CI, not visually inspected. The reproducibility environment pins Python 3.12.16 in CI and all 19 installed Python packages from [verified run #6](https://github.com/matheusmartinez776/customer-churn-prediction/actions/runs/49048600344). The IBM CSV is pinned to [commit d5371f5](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/d5371f5d83a446ad5673cbcca3b814b926491f8a). The lock targets Linux/Python 3.12; platform-specific wheels and numerical differences may vary. Package hashes and runner image are not pinned. The original metrics above remain attributed to run #1.
