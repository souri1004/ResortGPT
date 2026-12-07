
from pathlib import Path
import pandas as pd

# Project directories
ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "labels"


def load_data():
    """Load all Domain 3 datasets."""

    transactions = pd.read_csv(RAW / "fact_token_transactions.csv")
    customers = pd.read_csv(RAW / "dim_customers.csv")
    calendar = pd.read_csv(RAW / "dim_calendar.csv")
    properties = pd.read_csv(RAW / "dim_properties_partners.csv")

    fraud_labels = pd.read_csv(LABELS / "txn_fraud_ground_truth.csv")
    persona_labels = pd.read_csv(LABELS / "customer_persona_ground_truth.csv")

    return transactions, customers, calendar, properties, fraud_labels, persona_labels


def clean_data(data):
    """Clean transaction and customer datasets."""

    transactions, customers, calendar, properties, fraud_labels, persona_labels = data

    original_rows = len(transactions)

    # Remove exact duplicate transactions
    transactions = transactions.drop_duplicates(
        subset="txn_id", keep="first"
    ).copy()

    # Convert date columns
    transactions["timestamp"] = pd.to_datetime(
        transactions["timestamp"], errors="coerce"
    )

    customers["join_date"] = pd.to_datetime(
        customers["join_date"], errors="coerce"
    )

    calendar["date"] = pd.to_datetime(
        calendar["date"], errors="coerce"
    )

    # Handle optional missing values
    transactions["channel"] = transactions["channel"].fillna("Unknown")
    transactions["entity_id"] = transactions["entity_id"].fillna("Unknown")
    customers["home_region"] = customers["home_region"].fillna("Unknown")
    calendar["holiday_name"] = calendar["holiday_name"].fillna("No Holiday")

    # Check that transaction labels match cleaned transactions
    eval_data = transactions.merge(
        fraud_labels[["txn_id", "is_fraud", "fraud_type"]],
        on="txn_id",
        how="left",
        validate="one_to_one"
    )

    return (
        transactions, customers, calendar, properties,
        fraud_labels, persona_labels, eval_data, original_rows
    )


def main():
    print("\nLOADING DATA...")

    data = load_data()
    cleaned = clean_data(data)

    (transactions, customers, calendar, properties,
     fraud_labels, persona_labels, eval_data, original_rows) = cleaned

    print("\n========== DATA SUMMARY ==========")

    print("Original transactions:", original_rows)
    print("Clean transactions:", len(transactions))
    print("Duplicates removed:", original_rows - len(transactions))

    print("Customers:", len(customers))
    print("Calendar records:", len(calendar))
    print("Properties:", len(properties))

    print("\nTransaction types:")
    print(transactions["txn_type"].value_counts())

    print("\nFraud label distribution:")
    print(fraud_labels["is_fraud"].value_counts())

    print("\nMissing values after cleaning:")
    print(transactions.isnull().sum())

    print("\nUnmatched fraud labels:", eval_data["is_fraud"].isna().sum())

    print("\nCurrent outstanding token balance:")
    liability = customers["current_token_balance"].sum()
    print(f"{liability:,.0f} RT")

    print(f"USD liability: ${liability * 0.05:,.2f}")

    print("\nDATA PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
