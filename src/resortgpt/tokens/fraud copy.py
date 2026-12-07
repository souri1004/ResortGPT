"""Domain 3 fraud detection: explainable rules + time-aware Isolation Forest.

Ground-truth labels are used only after predictions are generated, for evaluation.
"""
from __future__ import annotations

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from data_loader import load_data, clean_data

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

# The supplied synthetic labels begin appearing in April 2026.
# We use this as a chronological holdout boundary, not as a model feature.
TEST_START = pd.Timestamp("2026-04-01")
ANOMALY_CONTAMINATION = 0.02  # operational review threshold, not a fraud label


def rolling_flag_count(tx: pd.DataFrame, flag: pd.Series, window: str) -> pd.Series:
    """Per-customer rolling count, including the current transaction."""
    result = pd.Series(0.0, index=tx.index)
    for _, group in tx.groupby("customer_id", sort=False):
        idx = group.index
        values = pd.Series(
            flag.loc[idx].astype(int).to_numpy(),
            index=pd.DatetimeIndex(group["timestamp"]),
        )
        counts = values.rolling(window, closed="both").sum()
        result.loc[idx] = counts.to_numpy()
    return result


def add_features(tx: pd.DataFrame, customers: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Create point-in-time transaction features using only current/past data."""
    tx = tx.merge(
        customers[["customer_id", "account_status"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )
    tx = tx.sort_values(["customer_id", "timestamp", "txn_id"]).reset_index(drop=True)

    outflow_types = ["redeem", "partner_transfer"]
    tx["is_outflow"] = tx["txn_type"].isin(outflow_types)
    tx["balance_drain_pct"] = (
        tx["token_amount"] / tx["balance_before"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)

    tx["days_since_previous_txn"] = (
        tx.groupby("customer_id", sort=False)["timestamp"]
        .diff().dt.total_seconds().div(86400)
    )

    window = f"{int(rules['velocity_window_hours'])}h"
    tx["outflow_count_24h"] = rolling_flag_count(tx, tx["is_outflow"], window)

    is_structuring = (
        (tx["txn_type"] == "partner_transfer")
        & (tx["token_amount"] >= rules["structuring_band_lower_rt"])
        & (tx["token_amount"] < rules["structuring_threshold_rt"])
    )
    tx["structuring_count_24h"] = rolling_flag_count(tx, is_structuring, window)

    # Historical 90-day transaction amount baseline; closed='left' excludes current txn.
    tx["amount_zscore_90d"] = np.nan
    for _, group in tx.groupby("customer_id", sort=False):
        idx = group.index
        amounts = pd.Series(
            group["token_amount"].astype(float).to_numpy(),
            index=pd.DatetimeIndex(group["timestamp"]),
        )
        rolling = amounts.rolling("90D", closed="left", min_periods=5)
        mean = rolling.mean()
        std = rolling.std(ddof=0).replace(0, np.nan)
        z = ((amounts - mean) / std).replace([np.inf, -np.inf], np.nan)
        tx.loc[idx, "amount_zscore_90d"] = z.to_numpy()

    tx["hour"] = tx["timestamp"].dt.hour
    tx["day_of_week"] = tx["timestamp"].dt.dayofweek
    tx["log_token_amount"] = np.log1p(tx["token_amount"].clip(lower=0))
    tx["log_balance_before"] = np.log1p(tx["balance_before"].clip(lower=0))
    tx["amount_zscore_90d"] = tx["amount_zscore_90d"].fillna(0).clip(-10, 10)
    tx["days_since_previous_txn"] = tx["days_since_previous_txn"].fillna(9999).clip(0, 9999)

    # Explicit, explainable rules from assumptions.yaml.
    tx["velocity_flag"] = (
        tx["is_outflow"]
        & (tx["outflow_count_24h"] > int(rules["velocity_max_redemptions"]))
    )
    tx["dormant_drain_flag"] = (
        tx["is_outflow"]
        & tx["account_status"].eq("Dormant")
        & (tx["days_since_previous_txn"] > int(rules["dormant_drain_days"]))
        & (tx["balance_drain_pct"] >= float(rules["dormant_drain_balance_pct"]))
    )
    tx["structuring_flag"] = (
        is_structuring
        & (tx["structuring_count_24h"] >= int(rules["structuring_min_count_24h"]))
    )
    tx["amount_anomaly_flag"] = (
        tx["is_outflow"]
        & (tx["amount_zscore_90d"] > float(rules["anomaly_zscore_threshold"]))
    )

    rule_columns = [
        "velocity_flag", "dormant_drain_flag",
        "structuring_flag", "amount_anomaly_flag",
    ]
    tx["rule_flag"] = tx[rule_columns].any(axis=1)
    return tx


def make_model_matrix(train: pd.DataFrame, score: pd.DataFrame):
    """Create matching numeric/one-hot matrices without looking at labels."""
    numeric_cols = [
        "log_token_amount", "log_balance_before", "balance_drain_pct",
        "days_since_previous_txn", "outflow_count_24h",
        "structuring_count_24h", "amount_zscore_90d", "hour", "day_of_week",
    ]
    categorical_cols = ["txn_type", "channel", "device_region"]

    def matrix(frame):
        numeric = frame[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        categorical = pd.get_dummies(
            frame[categorical_cols].fillna("Unknown").astype(str),
            dtype=float,
        )
        return pd.concat([numeric.reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)

    X_train = matrix(train)
    X_score = matrix(score).reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_score


def metric_row(name: str, actual: np.ndarray, pred: np.ndarray,
               score: np.ndarray, usd_values: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
    true_positive_mask = (actual == 1) & (pred == 1)
    false_positive_mask = (actual == 0) & (pred == 1)
    return {
        "Model": name,
        "Precision": precision_score(actual, pred, zero_division=0),
        "Recall": recall_score(actual, pred, zero_division=0),
        "F1 Score": f1_score(actual, pred, zero_division=0),
        "PR-AUC": average_precision_score(actual, score),
        "True Positives": int(tp),
        "False Positives": int(fp),
        "False Negatives": int(fn),
        "True Negatives": int(tn),
        "Fraud Value Identified (USD)": float(usd_values[true_positive_mask].sum()),
        "False-Alert Review Value (USD)": float(usd_values[false_positive_mask].sum()),
    }


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    print("Loading data...")
    data = load_data()
    cleaned = clean_data(data)
    tx = cleaned[0].copy()
    customers = cleaned[1].copy()
    labels = cleaned[4][["txn_id", "is_fraud", "fraud_type"]].copy()

    with open(RAW / "assumptions.yaml", "r", encoding="utf-8") as f:
        assumptions = yaml.safe_load(f)
    rules = assumptions["fraud_rules"]

    tx["timestamp"] = pd.to_datetime(tx["timestamp"], errors="coerce")
    tx = tx.dropna(subset=["timestamp"]).copy()
    tx = tx.sort_values(["customer_id", "timestamp", "txn_id"]).reset_index(drop=True)

    print("Engineering point-in-time features and business rules...")
    tx = add_features(tx, customers, rules)

    train_mask = tx["timestamp"] < TEST_START
    test_mask = tx["timestamp"] >= TEST_START
    train = tx.loc[train_mask].copy()
    test = tx.loc[test_mask].copy()

    if train.empty or test.empty:
        raise ValueError(f"Empty train/test split. Check TEST_START={TEST_START.date()}.")

    print(f"Training window: {train['timestamp'].min()} to {train['timestamp'].max()}")
    print(f"Holdout window:  {test['timestamp'].min()} to {test['timestamp'].max()}")
    print(f"Training rows: {len(train):,}; holdout rows: {len(test):,}")

    # Train the unsupervised detector on historical transactions not already
    # flagged by explicit rules. Labels are not merged until evaluation below.
    normal_train = train.loc[~train["rule_flag"]].copy()
    if len(normal_train) < 100:
        warnings.warn("Small normal training set; fitting on all pre-holdout rows.")
        normal_train = train

    X_train, X_test = make_model_matrix(normal_train, test)
    model = IsolationForest(
        n_estimators=300,
        contamination=ANOMALY_CONTAMINATION,
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )
    print("Training Isolation Forest on historical data...")
    model.fit(X_train)

    test["iforest_score"] = -model.decision_function(X_test)
    test["iforest_flag"] = model.predict(X_test) == -1
    test["is_alert"] = test["rule_flag"] | test["iforest_flag"]

    # Consistent risk score: every alert has a risk tier and reason.
    weights = {
        "velocity_flag": 35,
        "dormant_drain_flag": 45,
        "structuring_flag": 40,
        "amount_anomaly_flag": 30,
    }
    test["risk_score"] = sum(
        test[col].astype(int) * weight for col, weight in weights.items()
    ) + test["iforest_flag"].astype(int) * 20
    test["risk_score"] = test["risk_score"].clip(upper=100)
    test["risk_tier"] = np.select(
        [test["risk_score"] >= 75, test["risk_score"] >= 45, test["risk_score"] >= 20],
        ["Critical", "High", "Medium"],
        default="Low",
    )
    reason_map = {
        "velocity_flag": "More than allowed redemptions/transfers in 24h",
        "dormant_drain_flag": "Dormant account drained at least 75% after 180+ days",
        "structuring_flag": "Repeated transfers just below verification threshold",
        "amount_anomaly_flag": "Outflow exceeds customer's historical 90-day amount baseline",
        "iforest_flag": "Unusual combination of transaction behaviour features",
    }
    def reasons(row):
        active = [col for col in [*weights.keys(), "iforest_flag"] if bool(row[col])]
        return "; ".join(reason_map[col] for col in active)
    test["risk_reasons"] = test.apply(reasons, axis=1)

    # Merge labels only after predictions are complete; evaluation is holdout only.
    evaluation = test.merge(labels, on="txn_id", how="left", validate="one_to_one")
    if evaluation["is_fraud"].isna().any():
        raise ValueError("Some holdout transactions have no fraud ground-truth label.")
    y = evaluation["is_fraud"].astype(int).to_numpy()
    usd = evaluation["usd_equivalent"].astype(float).to_numpy()

    rule_cols = list(weights.keys())
    rule_score = evaluation[rule_cols].astype(int).mul(
        pd.Series(weights), axis=1
    ).sum(axis=1).to_numpy()
    iforest_score = evaluation["iforest_score"].to_numpy()
    combined_score = evaluation["risk_score"].to_numpy()

    predictions = {
        "Rule Based": evaluation["rule_flag"].astype(int).to_numpy(),
        "Isolation Forest": evaluation["iforest_flag"].astype(int).to_numpy(),
        "Combined (Rules + ML)": evaluation["is_alert"].astype(int).to_numpy(),
    }
    scores = {
        "Rule Based": rule_score,
        "Isolation Forest": iforest_score,
        "Combined (Rules + ML)": combined_score,
    }

    results = pd.DataFrame([
        metric_row(name, y, predictions[name], scores[name], usd)
        for name in predictions
    ])

    # Recall by injected fraud pattern helps identify blind spots.
    type_rows = []
    fraud_only = evaluation.loc[evaluation["is_fraud"].astype(int) == 1].copy()
    for fraud_type, group in fraud_only.groupby("fraud_type", dropna=False):
        row = {"Fraud Type": str(fraud_type), "Cases": int(len(group))}
        row_ids = group.index.to_numpy()
        for model_name, pred in predictions.items():
            row[f"{model_name} Recall"] = float(pred[row_ids].mean()) if len(row_ids) else 0.0
        type_rows.append(row)
    type_recall = pd.DataFrame(type_rows)

    # Save operational queue without labels, plus separate evaluation audit files.
    alert_cols = [
        "txn_id", "customer_id", "timestamp", "txn_type", "token_amount",
        "usd_equivalent", "channel", "device_region", "risk_score",
        "risk_tier", "risk_reasons", "iforest_score", "rule_flag", "iforest_flag",
    ]
    alerts = evaluation.loc[evaluation["is_alert"], alert_cols].copy()
    alerts = alerts.sort_values(["risk_score", "iforest_score"], ascending=False)
    alerts.to_csv(REPORTS / "fraud_alerts.csv", index=False)

    audit_cols = alert_cols + ["is_fraud", "fraud_type"]
    evaluation[audit_cols].to_csv(REPORTS / "fraud_holdout_predictions.csv", index=False)
    results.to_csv(REPORTS / "fraud_evaluation.csv", index=False)
    type_recall.to_csv(REPORTS / "fraud_type_recall.csv", index=False)

    joblib.dump(
        {
            "model": model,
            "feature_columns": X_train.columns.tolist(),
            "test_start": str(TEST_START.date()),
            "contamination": ANOMALY_CONTAMINATION,
            "rule_weights": weights,
        },
        REPORTS / "fraud_model.joblib",
    )

    metadata = {
        "train_start": str(train["timestamp"].min()),
        "train_end": str(train["timestamp"].max()),
        "test_start": str(test["timestamp"].min()),
        "test_end": str(test["timestamp"].max()),
        "train_rows": int(len(train)),
        "holdout_rows": int(len(test)),
        "holdout_fraud_cases": int(y.sum()),
        "alerts_in_holdout": int(evaluation["is_alert"].sum()),
        "labels_used_for_training": False,
    }
    with open(REPORTS / "fraud_evaluation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== FRAUD HOLDOUT SUMMARY ==========")
    print(f"Training transactions: {len(train):,}")
    print(f"Holdout transactions: {len(test):,}")
    print(f"Holdout labelled fraud cases: {int(y.sum()):,}")
    print(f"Rule-based alerts: {int(evaluation['rule_flag'].sum()):,}")
    print(f"Isolation Forest anomalies: {int(evaluation['iforest_flag'].sum()):,}")
    print(f"Combined alerts (union): {int(evaluation['is_alert'].sum()):,}")
    print("\n========== HOLDOUT MODEL EVALUATION ==========")
    print(results.round(4).to_string(index=False))
    print("\n========== RECALL BY FRAUD TYPE ==========\n")
    print(type_recall.round(4).to_string(index=False))
    print("\n========== RISK TIERS (HOLDOUT) ==========")
    print(test["risk_tier"].value_counts().to_string())
    print("\nReports saved in:", REPORTS)
    print("FRAUD DETECTION COMPLETED!")


if __name__ == "__main__":
    main()
