
from pathlib import Path
import pandas as pd
import yaml

from data_loader import load_data, clean_data

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"


def calculate_metrics(tx, customers, assumptions):
    token_value = assumptions["token_economics"]["token_usd_value"]

    # Separate transaction categories
    amounts = tx.groupby("txn_type")["token_amount"].sum()

    earned = amounts.get("earn", 0)
    purchased = amounts.get("purchase", 0)
    redeemed = amounts.get("redeem", 0)
    transferred = amounts.get("partner_transfer", 0)
    exchanged = amounts.get("exchange", 0)
    expired = amounts.get("expire", 0)

    issued = earned + purchased
    consumed = redeemed + transferred + exchanged

    # Customer liability: current snapshot
    outstanding = customers["current_token_balance"].sum()

    # Customer liability concentration
    balances = customers["current_token_balance"].sort_values(
        ascending=False
    )

    top_1_count = max(1, int(len(balances) * 0.01))
    top_10_count = max(1, int(len(balances) * 0.10))

    top_1_share = balances.head(top_1_count).sum() / outstanding
    top_10_share = balances.head(top_10_count).sum() / outstanding

    metrics = {
        "Total Transactions": len(tx),
        "Total Customers": len(customers),
        "Earned Tokens": earned,
        "Purchased Tokens": purchased,
        "Total Tokens Issued": issued,
        "Redeemed Tokens": redeemed,
        "Partner Transfers": transferred,
        "Exchange Tokens": exchanged,
        "Expired Tokens": expired,
        "Total Tokens Consumed": consumed,
        "Net Token Flow": issued - consumed - expired,
        "Outstanding Liability (RT)": outstanding,
        "Outstanding Liability (USD)": outstanding * token_value,
        "Redemption Rate": redeemed / issued if issued else 0,
        "Burn-to-Earn Ratio": consumed / earned if earned else 0,
        "Burn-to-Issued Ratio": consumed / issued if issued else 0,
        "Breakage Rate": expired / issued if issued else 0,
        "Partner Share": transferred / consumed if consumed else 0,
        "Top 1% Liability Share": top_1_share,
        "Top 10% Liability Share": top_10_share,
        "Average Customer Balance": balances.mean()
    }

    return metrics


def monthly_analysis(tx):

    tx = tx.copy()
    tx["month"] = tx["timestamp"].dt.to_period("M").astype(str)

    tx["issued"] = tx.apply(
        lambda x: x["token_amount"]
        if x["txn_type"] in ["earn", "purchase"] else 0, axis=1
    )

    tx["redeemed"] = tx.apply(
        lambda x: x["token_amount"]
        if x["txn_type"] == "redeem" else 0, axis=1
    )

    tx["expired"] = tx.apply(
        lambda x: x["token_amount"]
        if x["txn_type"] == "expire" else 0, axis=1
    )

    tx["transferred"] = tx.apply(
        lambda x: x["token_amount"]
        if x["txn_type"] == "partner_transfer" else 0, axis=1
    )

    tx["exchanged"] = tx.apply(
        lambda x: x["token_amount"]
        if x["txn_type"] == "exchange" else 0, axis=1
    )

    monthly = tx.groupby("month").agg(
        transactions=("txn_id", "count"),
        issued=("issued", "sum"),
        redeemed=("redeemed", "sum"),
        expired=("expired", "sum"),
        transferred=("transferred", "sum"),
        exchanged=("exchanged", "sum")
    ).reset_index()

    monthly["consumed"] = (
        monthly["redeemed"]
        + monthly["transferred"]
        + monthly["exchanged"]
    )

    monthly["net_flow"] = (
        monthly["issued"] - monthly["consumed"] - monthly["expired"]
    )

    return monthly


def main():

    REPORTS.mkdir(exist_ok=True)

    print("Loading data...")

    data = load_data()
    cleaned = clean_data(data)

    tx, customers = cleaned[0], cleaned[1]

    with open(RAW / "assumptions.yaml") as f:
        assumptions = yaml.safe_load(f)

    print("Calculating token economy KPIs...")

    metrics = calculate_metrics(tx, customers, assumptions)

    monthly = monthly_analysis(tx)

    # Save reports
    summary = pd.DataFrame(
        list(metrics.items()), columns=["Metric", "Value"]
    )

    summary.to_csv(REPORTS / "token_kpis.csv", index=False)

    monthly.to_csv(
        REPORTS / "monthly_token_metrics.csv", index=False
    )

    customers.sort_values(
        "current_token_balance", ascending=False
    ).to_csv(REPORTS / "customer_balances.csv", index=False)

    # Display results
    print("\n========== TOKEN ECONOMY KPIs ==========")

    for name, value in metrics.items():
        if "Rate" in name or "Ratio" in name or "Share" in name:
            print(f"{name}: {value:.2%}")
        elif "USD" in name:
            print(f"{name}: ${value:,.2f}")
        else:
            print(f"{name}: {value:,.2f}")

    print("\n========== MONTHLY DATA ==========")
    print(monthly.tail(6).to_string(index=False))

    print("\nReports saved in:", REPORTS)
    print("TOKEN ANALYTICS COMPLETED!")


if __name__ == "__main__":
    main()
