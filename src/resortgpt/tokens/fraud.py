
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score
)

from data_loader import load_data, clean_data

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"


def rolling_customer_count(tx, flag, window):
    """Calculate rolling transaction counts for each customer."""

    result = pd.Series(0.0, index=tx.index)

    for indices in tx.groupby("customer_id", sort=False).indices.values():
        group = tx.iloc[indices]

        values = pd.Series(
            flag.loc[group.index].astype(int).to_numpy(),
            index=group["timestamp"]
        )

        counts = values.rolling(window, closed="both").sum()
        result.loc[group.index] = counts.to_numpy()

    return result


def evaluate_model(name, actual, predictions, scores, exposure):
    """Evaluate fraud predictions against ground-truth labels."""

    return {
        "Model": name,
        "Precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "Recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(actual, scores),
        "Fraud Cases Detected": int(
            ((predictions == 1) & (actual == 1)).sum()
        ),
        "USD Exposure Detected": exposure
    }


def main():
    REPORTS.mkdir(exist_ok=True)

    print("Loading transaction data...")

    data = load_data()
    cleaned = clean_data(data)

    tx = cleaned[0].copy().reset_index(drop=True)
    customers = cleaned[1]
    fraud_labels = cleaned[4]

    with open(RAW / "assumptions.yaml") as f:
        assumptions = yaml.safe_load(f)

    rules = assumptions["fraud_rules"]

    tx = tx.sort_values(
        ["customer_id", "timestamp", "txn_id"]
    ).reset_index(drop=True)

    # -------------------------------
    # 1. FEATURE ENGINEERING
    # -------------------------------

    print("Creating transaction features...")

    outflow_types = ["redeem", "partner_transfer", "exchange"]

    tx["is_outflow"] = tx["txn_type"].isin(outflow_types)

    tx["balance_drain_pct"] = (
        tx["token_amount"] /
        tx["balance_before"].replace(0, np.nan)
    )

    tx["days_since_previous_txn"] = (
        tx.groupby("customer_id")["timestamp"]
        .diff()
        .dt.total_seconds() / 86400
    )

    tx["outflow_count_24h"] = rolling_customer_count(
        tx,
        tx["is_outflow"],
        f"{rules['velocity_window_hours']}h"
    )

    # Historical 90-day amount baseline
    tx["amount_zscore_90d"] = np.nan

    for indices in tx.groupby("customer_id", sort=False).indices.values():
        group = tx.iloc[indices]

        amounts = pd.Series(
            group["token_amount"].astype(float).to_numpy(),
            index=group["timestamp"]
        )

        historical_mean = amounts.rolling(
            "90D", closed="left", min_periods=5
        ).mean()

        historical_std = amounts.rolling(
            "90D", closed="left", min_periods=5
        ).std()

        zscore = (
            (amounts - historical_mean) /
            historical_std.replace(0, np.nan)
        )

        tx.loc[group.index, "amount_zscore_90d"] = zscore.to_numpy()

    # -------------------------------
    # 2. RULE-BASED FRAUD DETECTION
    # -------------------------------

    print("Applying business fraud rules...")

    tx["velocity_flag"] = (
        tx["is_outflow"] &
        (tx["outflow_count_24h"] > rules["velocity_max_redemptions"])
    )

    tx["dormant_drain_flag"] = (
        tx["is_outflow"] &
        (tx["days_since_previous_txn"] > rules["dormant_drain_days"]) &
        (tx["balance_drain_pct"] >= rules["dormant_drain_balance_pct"])
    )

    is_structuring_transaction = (
        (tx["txn_type"] == "partner_transfer") &
        (tx["token_amount"] >= rules["structuring_band_lower_rt"]) &
        (tx["token_amount"] < rules["structuring_threshold_rt"])
    )

    tx["structuring_count_24h"] = rolling_customer_count(
        tx,
        is_structuring_transaction,
        f"{rules['velocity_window_hours']}h"
    )

    tx["structuring_flag"] = (
        tx["structuring_count_24h"] >= rules["structuring_min_count_24h"]
    )

    tx["amount_anomaly_flag"] = (
        tx["is_outflow"] &
        (tx["amount_zscore_90d"] > rules["anomaly_zscore_threshold"])
    )

    rule_columns = [
        "velocity_flag",
        "dormant_drain_flag",
        "structuring_flag",
        "amount_anomaly_flag"
    ]

    tx["rule_flag"] = tx[rule_columns].any(axis=1)

    # -------------------------------
    # 3. ISOLATION FOREST
    # -------------------------------

    print("Training Isolation Forest...")

    tx["hour"] = tx["timestamp"].dt.hour
    tx["day_of_week"] = tx["timestamp"].dt.dayofweek

    numeric_features = [
        "token_amount",
        "usd_equivalent",
        "balance_before",
        "balance_after",
        "balance_drain_pct",
        "days_since_previous_txn",
        "hour",
        "day_of_week"
    ]

    categorical_features = [
        "txn_type", "channel", "device_region"
    ]

    numeric = tx[numeric_features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    categorical = pd.get_dummies(
        tx[categorical_features].fillna("Unknown"),
        dtype=float
    )

    X = pd.concat([numeric, categorical], axis=1)

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X)

    tx["iforest_anomaly_flag"] = model.predict(X) == -1
    tx["iforest_anomaly_score"] = -model.decision_function(X)

    # Save model for future dashboard use
    joblib.dump(
        {"model": model, "features": X.columns.tolist()},
        REPORTS / "fraud_model.joblib"
    )

    # -------------------------------
    # 4. COMBINED RISK SCORING
    # -------------------------------

    weights = {
        "velocity_flag": 35,
        "dormant_drain_flag": 45,
        "structuring_flag": 40,
        "amount_anomaly_flag": 30,
        "iforest_anomaly_flag": 15
    }

    tx["risk_score"] = sum(
        tx[column].astype(int) * weight
        for column, weight in weights.items()
    ).clip(upper=100)

    tx["risk_tier"] = np.select(
        [
            tx["risk_score"] >= 80,
            tx["risk_score"] >= 50,
            tx["risk_score"] >= 25
        ],
        ["Critical", "High", "Medium"],
        default="Low"
    )

    reason_names = {
        "velocity_flag": "High transaction velocity",
        "dormant_drain_flag": "Dormant account balance drain",
        "structuring_flag": "Suspicious split transfers",
        "amount_anomaly_flag": "Unusual transaction amount",
        "iforest_anomaly_flag": "Machine learning anomaly"
    }

    def get_reasons(row):
        return "; ".join(
            reason for column, reason in reason_names.items()
            if row[column]
        )

    tx["risk_reasons"] = tx.apply(get_reasons, axis=1)

    tx["is_alert"] = (
        tx["rule_flag"] | tx["iforest_anomaly_flag"]
    )

    # -------------------------------
    # 5. EVALUATION USING LABELS
    # -------------------------------

    print("Evaluating fraud detection...")

    evaluation = tx.merge(
        fraud_labels[["txn_id", "is_fraud"]],
        on="txn_id",
        how="left",
        validate="one_to_one"
    )

    y = evaluation["is_fraud"].astype(int).to_numpy()

    exposure = evaluation["usd_equivalent"].to_numpy()

    predictions = {
        "Rule Based": evaluation["rule_flag"].to_numpy(),
        "Isolation Forest": evaluation["iforest_anomaly_flag"].to_numpy(),
        "Combined": (evaluation["risk_score"] >= 25).to_numpy()
    }

    scores = {
        "Rule Based": evaluation[rule_columns].sum(axis=1).to_numpy(),
        "Isolation Forest": evaluation["iforest_anomaly_score"].to_numpy(),
        "Combined": evaluation["risk_score"].to_numpy()
    }

    results = []

    for name in predictions:
        pred = predictions[name].astype(int)

        caught_exposure = exposure[
            (pred == 1) & (y == 1)
        ].sum()

        results.append(
            evaluate_model(
                name, y, pred, scores[name], caught_exposure
            )
        )

    results = pd.DataFrame(results)

    # -------------------------------
    # 6. SAVE OUTPUTS
    # -------------------------------

    alert_columns = [
        "txn_id", "customer_id", "timestamp",
        "txn_type", "token_amount", "usd_equivalent",
        "risk_score", "risk_tier", "risk_reasons"
    ]

    alerts = tx[tx["is_alert"]][alert_columns].copy()

    alerts = alerts.sort_values(
        "risk_score", ascending=False
    )

    alerts.to_csv(REPORTS / "fraud_alerts.csv", index=False)
    results.to_csv(REPORTS / "fraud_evaluation.csv", index=False)

    # -------------------------------
    # 7. DISPLAY RESULTS
    # -------------------------------

    print("\n========== FRAUD DETECTION ==========")

    print("Total transactions:", len(tx))
    print("Total labelled fraud cases:", int(y.sum()))
    print("Rule-based alerts:", int(tx["rule_flag"].sum()))
    print("Isolation Forest anomalies:", int(tx["iforest_anomaly_flag"].sum()))
    print("Combined alerts:", len(alerts))

    print("\nRisk tier distribution:")
    print(tx["risk_tier"].value_counts())

    print("\n========== MODEL EVALUATION ==========")
    print(results.round(4).to_string(index=False))

    print("\nReports saved in:", REPORTS)
    print("FRAUD DETECTION COMPLETED!")


if __name__ == "__main__":
    main()
