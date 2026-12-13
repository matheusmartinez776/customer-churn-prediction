import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, accuracy_score, confusion_matrix,
                             RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay)

SEED = 42
NUM = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CAT = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
       "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
       "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
       "PaperlessBilling", "PaymentMethod"]

def prepare(df):
    if df.customerID.isna().any() or df.customerID.duplicated().any():
        raise ValueError("Missing or duplicate customer IDs")
    if not df.Churn.isin(["Yes", "No"]).all():
        raise ValueError("Invalid target")
    x = df[NUM + CAT].copy()
    for col in NUM:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    return x, df.Churn.map({"No": 0, "Yes": 1}).astype(int)

def pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    return Pipeline([("prep", prep), ("model", model)])

def train(path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path)
    x, y = prepare(df)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=.2, random_state=SEED, stratify=y)
    models = {"dummy": DummyClassifier(strategy="prior"),
              "logistic": LogisticRegression(max_iter=2000, random_state=SEED),
              "random_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                      random_state=SEED, n_jobs=1)}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = {}
    for name, model in models.items():
        scores[name] = float(cross_val_score(pipeline(model), xtr, ytr, cv=cv, scoring="roc_auc").mean())
    best = max(scores, key=scores.get)
    fitted = pipeline(models[best]).fit(xtr, ytr)
    prob = fitted.predict_proba(xte)[:,1]
    pred = (prob >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0,1]).ravel()
    result = {"rows": len(df), "churn_count": int(y.sum()), "churn_rate": float(y.mean()),
              "train_rows": len(xtr), "test_rows": len(xte), "cv_roc_auc": scores,
              "selected_model": best, "threshold": .5,
              "test": {"roc_auc": roc_auc_score(yte, prob), "average_precision": average_precision_score(yte, prob),
                       "accuracy": accuracy_score(yte,pred), "precision": precision_score(yte,pred,zero_division=0),
                       "recall": recall_score(yte,pred,zero_division=0), "f1": f1_score(yte,pred,zero_division=0),
                       "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}
    (out/"metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    for name, display in [("roc", RocCurveDisplay.from_predictions(yte,prob)),
                          ("precision_recall", PrecisionRecallDisplay.from_predictions(yte,prob)),
                          ("confusion_matrix", ConfusionMatrixDisplay.from_predictions(yte,pred,labels=[0,1]))]:
        display.figure_.tight_layout()
        display.figure_.savefig(out/f"{name}.png", dpi=150)
        plt.close(display.figure_)
    rates = df.groupby("Contract").Churn.apply(lambda s: (s=="Yes").mean())
    rates.to_csv(out/"contract_churn.csv")
    ax = rates.plot.bar(ylabel="Observed churn rate", title="Churn by contract")
    ax.figure.tight_layout()
    ax.figure.savefig(out/"contract_churn.png", dpi=150)
    plt.close(ax.figure)
    joblib.dump(fitted, out/"model.joblib")
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    train(args.csv,args.out)
