
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

from data_loader import load_data, clean_data


ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"

# Business recommendations for each customer group
PERSONA_ACTIONS = {
    "High_Engagement": "Offer premium rewards and personalized loyalty benefits.",
    "Low_Engagement": "Launch reactivation campaigns and targeted engagement offers.",
    "Dormant_At_Risk": "Send reactivation offers and review account inactivity.",
    "Partner_Burner": "Review partner transaction economics and associated costs.",
    "Liability_Hoarder": "Launch targeted redemption campaigns to reduce outstanding liability.",
    "Active_Whale": "Offer VIP retention benefits and premium loyalty rewards.",
    "Engaged_Customers": "Offer personalized loyalty campaigns.",
}


def create_customer_features(tx, customers):
    """Create behavioural features for every customer."""

    tx = tx.copy()

    # Transaction amounts by category
    transaction_types = {
        "earned": "earn",
        "purchased": "purchase",
        "redeemed": "redeem",
        "partner": "partner_transfer",
        "exchanged": "exchange",
        "expired": "expire",
    }

    for feature, txn_type in transaction_types.items():
        tx[feature] = np.where(
            tx["txn_type"] == txn_type,
            tx["token_amount"],
            0
        )

    # Monthly activity
    tx["month"] = tx["timestamp"].dt.to_period("M").astype(str)

    # Aggregate customer transactions
    grouped = tx.groupby("customer_id").agg(
        txn_count=("txn_id", "count"),
        last_txn=("timestamp", "max"),
        total_activity=("token_amount", "sum"),
        avg_txn_amount=("token_amount", "mean"),
        earned=("earned", "sum"),
        purchased=("purchased", "sum"),
        redeemed=("redeemed", "sum"),
        partner=("partner", "sum"),
        exchanged=("exchanged", "sum"),
        expired=("expired", "sum"),
        active_months=("month", "nunique"),
    ).reset_index()

    # Merge with customer profiles
    df = customers.merge(
        grouped,
        on="customer_id",
        how="left",
        validate="one_to_one"
    )

    numeric_columns = [
        "txn_count", "total_activity", "avg_txn_amount",
        "earned", "purchased", "redeemed",
        "partner", "exchanged", "expired", "active_months"
    ]

    df[numeric_columns] = df[numeric_columns].fillna(0)

    # Recency: days since the customer's last transaction
    reference_date = tx["timestamp"].max()

    df["recency_days"] = (
        reference_date - df["last_txn"]
    ).dt.total_seconds().div(86400).fillna(9999)

    # Customer spending behaviour
    df["total_outflow"] = (
        df["redeemed"] + df["partner"] + df["exchanged"]
    )

    df["partner_share"] = (
        df["partner"] /
        df["total_outflow"].replace(0, np.nan)
    ).fillna(0)

    df["burn_ratio"] = (
        df["total_outflow"] /
        (df["earned"] + df["purchased"]).replace(0, np.nan)
    ).fillna(0)

    return df


def find_best_k(X_scaled):
    """Find the best cluster count using silhouette score."""

    unique_rows = np.unique(X_scaled, axis=0).shape[0]
    max_k = min(8, unique_rows - 1, len(X_scaled) - 1)

    if max_k < 2:
        raise ValueError(
            "Not enough distinct customer profiles for clustering."
        )

    results = {}

    print("\n========== FINDING OPTIMAL CLUSTERS ==========")

    for k in range(2, max_k + 1):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=20
        )

        labels = model.fit_predict(X_scaled)

        score = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(2000, len(X_scaled)),
            random_state=42
        )

        results[k] = score

        print(f"K = {k}: Silhouette Score = {score:.4f}")

    best_k = max(results, key=results.get)

    return best_k, results


def assign_segment_names(profiles, best_k):
    """Assign descriptive names based on actual cluster behaviour."""

    remaining = list(profiles.index)
    names = {}

    # Rank cluster characteristics
    rank = profiles.rank(pct=True)

    def assign(score, name):
        if not remaining:
            return

        score = score.reindex(remaining).fillna(0)

        selected = score.idxmax()

        names[selected] = name
        remaining.remove(selected)

    # Two clusters: do not force four personas
    if best_k == 2:

        engagement_score = (
            rank["avg_activity"]
            + rank["avg_transactions"]
            + rank["avg_active_months"]
            - rank["median_recency"]
            - rank["dormant_share"]
        )

        assign(
            engagement_score,
            "High_Engagement"
        )

        assign(
            pd.Series(0, index=profiles.index),
            "Low_Engagement"
        )

    else:

        # First identify dormant customers
        dormant_score = (
            rank["median_recency"]
            + rank["dormant_share"]
        )

        assign(
            dormant_score,
            "Dormant_At_Risk"
        )

        # Identify partner-heavy customers
        assign(
            rank["partner_share"],
            "Partner_Burner"
        )

        if best_k == 3:

            assign(
                rank["avg_activity"] + rank["avg_transactions"],
                "Engaged_Customers"
            )

        else:

            # Identify customers holding large balances
            hoarder_score = (
                rank["avg_balance"]
                - rank["burn_ratio"]
            )

            assign(
                hoarder_score,
                "Liability_Hoarder"
            )

            # Identify highly active customers
            active_score = (
                rank["avg_activity"]
                + rank["avg_transactions"]
                + rank["avg_active_months"]
            )

            assign(
                active_score,
                "Active_Whale"
            )

    # Additional clusters are retained rather than discarded
    for i, cluster in enumerate(remaining, start=1):
        names[cluster] = f"Other_Segment_{i}"

    return names


def build_profiles(df):
    """Summarize the behaviour of each customer cluster."""

    profiles = df.groupby("cluster_id").agg(
        customers=("customer_id", "count"),
        avg_balance=("current_token_balance", "mean"),
        median_recency=("recency_days", "median"),
        avg_transactions=("txn_count", "mean"),
        avg_activity=("total_activity", "mean"),
        avg_active_months=("active_months", "mean"),
        avg_partner_tokens=("partner", "mean"),
        partner_share=("partner_share", "mean"),
        burn_ratio=("burn_ratio", "mean"),
        dormant_share=(
            "account_status",
            lambda x: (x == "Dormant").mean()
        )
    )

    return profiles


def main():

    REPORTS.mkdir(exist_ok=True)

    print("Loading customer data...")

    # Load datasets
    data = load_data()
    cleaned = clean_data(data)

    tx = cleaned[0]
    customers = cleaned[1]
    persona_labels = cleaned[5]

    print("Creating customer features...")

    df = create_customer_features(tx, customers)

    # Log transformation for skewed financial features
    log_columns = [
        "current_token_balance",
        "total_activity",
        "total_outflow",
        "avg_txn_amount"
    ]

    for col in log_columns:
        df["log_" + col] = np.log1p(
            pd.to_numeric(df[col], errors="coerce").clip(lower=0)
        )

    # Selected numeric features
    numeric_features = [
        "recency_days",
        "txn_count",
        "active_months",
        "log_current_token_balance",
        "log_total_activity",
        "log_total_outflow",
        "log_avg_txn_amount",
        "partner_share",
        "burn_ratio"
    ]

    # Customer profile features
    categorical_features = [
        "loyalty_tier",
        "home_region",
        "ownership_type",
        "account_status"
    ]

    X_numeric = df[numeric_features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    X_categorical = pd.get_dummies(
        df[categorical_features].fillna("Unknown"),
        dtype=float
    )

    X = pd.concat(
        [X_numeric, X_categorical],
        axis=1
    )

    # Scale features
    print("Standardizing customer features...")

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Find optimal K
    best_k, scores = find_best_k(X_scaled)

    print(f"\nSelected K = {best_k}")

    # Final K-Means model
    print("\nTraining final K-Means model...")

    model = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=20
    )

    df["cluster_id"] = model.fit_predict(X_scaled)

    # Generate cluster profiles
    profiles = build_profiles(df)

    # Assign descriptive names
    names = assign_segment_names(profiles, best_k)

    df["segment_name"] = df["cluster_id"].map(names)

    profiles["segment_name"] = profiles.index.map(names)

    # Management recommendations
    profiles["recommendation"] = (
        profiles["segment_name"]
        .map(PERSONA_ACTIONS)
        .fillna(
            "Analyse this group and develop a targeted customer strategy."
        )
    )

    # Evaluate against ground-truth labels
    evaluation = df[
        ["customer_id", "cluster_id", "segment_name"]
    ].merge(
        persona_labels,
        on="customer_id",
        how="inner",
        validate="one_to_one"
    )

    ari = adjusted_rand_score(
        evaluation["true_persona"],
        evaluation["cluster_id"]
    )

    # Evaluation confusion/cross-tabulation
    comparison = pd.crosstab(
        evaluation["true_persona"],
        evaluation["segment_name"]
    )

    # Save customer-level segmentation
    df[[
        "customer_id",
        "cluster_id",
        "segment_name",
        "current_token_balance",
        "txn_count",
        "recency_days",
        "partner_share",
        "burn_ratio"
    ]].to_csv(
        REPORTS / "customer_segments.csv",
        index=False
    )

    # Save segment profiles
    profiles.to_csv(
        REPORTS / "segment_profiles.csv"
    )

    # Save silhouette scores
    pd.DataFrame({
        "k": list(scores.keys()),
        "silhouette_score": list(scores.values())
    }).to_csv(
        REPORTS / "silhouette_scores.csv",
        index=False
    )

    # Save persona comparison
    comparison.to_csv(
        REPORTS / "persona_comparison.csv"
    )

    # Save evaluation metrics
    pd.DataFrame({
        "metric": [
            "selected_k",
            "silhouette_score",
            "adjusted_rand_index"
        ],
        "value": [
            best_k,
            scores[best_k],
            ari
        ]
    }).to_csv(
        REPORTS / "segmentation_evaluation.csv",
        index=False
    )

    # Save trained model and preprocessing objects
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": X.columns.tolist(),
            "cluster_names": names,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features
        },
        REPORTS / "segmentation_model.joblib"
    )

    # Display results
    print("\n========== SEGMENTATION RESULTS ==========")

    print("Total customers:", len(df))
    print("Selected clusters:", best_k)
    print("Silhouette Score:", round(scores[best_k], 4))
    print("Adjusted Rand Index:", round(ari, 4))

    print("\n========== CUSTOMER DISTRIBUTION ==========")

    print(
        df["segment_name"]
        .value_counts()
        .to_string()
    )

    print("\n========== SEGMENT PROFILES ==========")

    print(
        profiles[
            [
                "segment_name",
                "customers",
                "avg_balance",
                "median_recency",
                "avg_transactions",
                "partner_share",
                "recommendation"
            ]
        ].round(2).to_string(index=False)
    )

    print("\n========== PERSONA COMPARISON ==========")
    print(comparison.to_string())

    print("\nReports saved in:", REPORTS)

    print("\nCUSTOMER SEGMENTATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
