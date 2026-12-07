"""Rule-based executive recommendations for Domain 3 Token Intelligence.

Reads the reports produced by metrics.py, fraud.py, segments.py and
redemption_forecast.py. It does not claim that alerts are confirmed fraud or
that forecast liability reductions are guaranteed savings.
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"


def load_kpis() -> dict[str, float]:
    path = REPORTS / "token_kpis.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Run metrics.py first.")
    frame = pd.read_csv(path)
    if not {"Metric", "Value"}.issubset(frame.columns):
        raise ValueError("token_kpis.csv must contain Metric and Value columns.")
    result = {}
    for _, row in frame.iterrows():
        try:
            result[str(row["Metric"])] = float(row["Value"])
        except (TypeError, ValueError):
            continue
    return result


def add(rows, priority, area, finding, action, evidence, impact="Not quantified"):
    rows.append({
        "priority": priority,
        "area": area,
        "finding": finding,
        "recommended_action": action,
        "evidence": evidence,
        "potential_financial_impact": impact,
    })


def main() -> None:
    REPORTS.mkdir(exist_ok=True)

    assumptions_path = RAW / "assumptions.yaml"
    with assumptions_path.open("r", encoding="utf-8") as handle:
        assumptions = yaml.safe_load(handle)

    economics = assumptions["token_economics"]
    token_usd = float(economics["token_usd_value"])
    burn_min = float(economics["target_burn_to_earn_min"])
    burn_max = float(economics["target_burn_to_earn_max"])

    kpis = load_kpis()
    rows: list[dict] = []

    # 1. Liability outlook
    forecast_path = REPORTS / "redemption_liability_forecast.csv"
    if not forecast_path.exists():
        raise FileNotFoundError(
            "Missing redemption_liability_forecast.csv. Run redemption_forecast.py first."
        )
    forecast = pd.read_csv(forecast_path)
    required_forecast = {"month", "projected_liability_rt", "projected_liability_usd"}
    if not required_forecast.issubset(forecast.columns) or forecast.empty:
        raise ValueError("The liability forecast file is empty or has unexpected columns.")

    current_rt = kpis.get("Outstanding Liability (RT)")
    current_usd = kpis.get("Outstanding Liability (USD)")
    if current_rt is None:
        raise ValueError("Outstanding Liability (RT) is missing from token_kpis.csv.")

    last = forecast.sort_values("month").iloc[-1]
    projected_rt = float(last["projected_liability_rt"])
    projected_usd = float(last["projected_liability_usd"])
    delta_rt = projected_rt - current_rt
    delta_usd = projected_usd - (current_usd if current_usd is not None else current_rt * token_usd)
    growth_pct = delta_rt / current_rt if current_rt else 0.0

    if delta_rt > 0:
        add(
            rows, "High", "Liability management",
            f"The 12-month scenario projects liability at {projected_rt:,.0f} RT "
            f"({projected_usd:,.0f} USD), up {delta_rt:,.0f} RT ({growth_pct:.1%}) "
            f"from the current balance snapshot.",
            "Plan a targeted redemption campaign and review token issuance incentives. "
            "Track monthly earned, purchased, redeemed, partner-transfer, exchange and expiry flows.",
            f"Current: {current_rt:,.0f} RT; forecast month: {last['month']}; "
            f"forecast: {projected_rt:,.0f} RT.",
            f"Scenario increase: approximately ${delta_usd:,.0f}; this is projected liability growth, not guaranteed savings."
        )
    else:
        add(
            rows, "Medium", "Liability management",
            f"The 12-month scenario projects liability at {projected_rt:,.0f} RT, "
            f"{abs(growth_pct):.1%} below the current balance snapshot.",
            "Continue monitoring issuance and redemption monthly; validate the projection against actual ledger balances.",
            f"Current: {current_rt:,.0f} RT; forecast month: {last['month']}.",
            "No savings claimed."
        )

    # 2. Burn-to-earn ratio against the provided business guardrails
    burn = kpis.get("Burn-to-Earn Ratio")
    if burn is not None:
        if burn < burn_min:
            priority = "High"
            finding = f"Burn-to-earn is {burn:.2%}, below the {burn_min:.0%} lower target."
            action = "Review issuance promotions and launch targeted redemption incentives to slow liability accumulation."
        elif burn > burn_max:
            priority = "High"
            finding = f"Burn-to-earn is {burn:.2%}, above the {burn_max:.0%} upper target."
            action = "Check redemption inventory and partner capacity before accelerating further token burn."
        else:
            priority = "Monitor"
            finding = f"Burn-to-earn is {burn:.2%}, within the supplied {burn_min:.0%}–{burn_max:.0%} target range."
            action = "Maintain current controls and monitor the ratio monthly for movement outside the target range."
        add(rows, priority, "Token economy health", finding, action,
            f"Burn-to-earn: {burn:.2%}; configured target: {burn_min:.0%}–{burn_max:.0%}.")

    # 3. Partner usage: factual monitoring recommendation, not an assumed breach
    partner_share = kpis.get("Partner Share")
    partner_rt = kpis.get("Partner Transfers")
    if partner_share is not None and partner_rt is not None:
        add(
            rows, "Medium", "Partner economics",
            f"Partner transfers represent {partner_share:.2%} of total token consumption.",
            "Reconcile partner settlements and compare partner redemption cost, fees and customer value by partner before changing incentives.",
            f"Partner transfers: {partner_rt:,.0f} RT; share of consumed tokens: {partner_share:.2%}.",
            "Financial impact requires partner settlement and margin data."
        )

    # 4. Customer segmentation actions
    segment_path = REPORTS / "customer_segments.csv"
    if segment_path.exists():
        segments = pd.read_csv(segment_path)
        required = {"segment_name", "customer_id", "current_token_balance"}
        if required.issubset(segments.columns):
            segment_summary = segments.groupby("segment_name").agg(
                customers=("customer_id", "nunique"),
                balance_rt=("current_token_balance", "sum"),
            ).reset_index()
            total_balance = float(segment_summary["balance_rt"].sum())
            for _, seg in segment_summary.iterrows():
                name = str(seg["segment_name"])
                count = int(seg["customers"])
                balance = float(seg["balance_rt"])
                share = balance / total_balance if total_balance else 0.0
                if "Low_Engagement" in name or "Dormant" in name:
                    action = "Run a controlled reactivation campaign; prioritize customers with higher balances and verify account status before outreach."
                    priority = "High"
                elif "Liability_Hoarder" in name:
                    action = "Offer relevant redemption options to customers holding large unused balances; measure redemption uplift and campaign cost."
                    priority = "High"
                elif "Partner_Burner" in name:
                    action = "Review partner preference, settlement costs and repeat usage; retain profitable partner behaviour."
                    priority = "Medium"
                elif "Active_Whale" in name or "High_Engagement" in name:
                    action = "Use retention benefits and personalized offers while monitoring reward cost and incremental activity."
                    priority = "Medium"
                else:
                    action = "Review this group's behaviour and test a small targeted campaign before scaling."
                    priority = "Monitor"
                add(
                    rows, priority, "Customer segmentation",
                    f"{name}: {count:,} customers hold {balance:,.0f} RT ({share:.1%} of balances in the segmented file).",
                    action,
                    f"Segment: {name}; customers: {count:,}; balance: {balance:,.0f} RT.",
                    "Campaign impact must be measured through a controlled test."
                )
        else:
            print("Warning: customer_segments.csv has unexpected columns; skipping segment actions.")
    else:
        print("Warning: customer_segments.csv not found; skipping segment actions.")

    # 5. Fraud investigation queue. These are alerts, not confirmed fraud.
    fraud_path = REPORTS / "fraud_alerts.csv"
    if fraud_path.exists():
        fraud = pd.read_csv(fraud_path)
        if "risk_tier" in fraud.columns:
            high_critical = fraud[fraud["risk_tier"].astype(str).str.lower().isin(["high", "critical"])]
            review_value = (
                float(high_critical["usd_equivalent"].sum())
                if "usd_equivalent" in high_critical.columns else None
            )
            value_text = (
                f"; associated transaction value: ${review_value:,.2f}"
                if review_value is not None else ""
            )
            add(
                rows, "High", "Fraud investigation",
                f"{len(high_critical):,} high/critical alerts require analyst review{value_text}.",
                "Prioritize critical cases, inspect reason codes and customer history, and require human review before blocking accounts or reversing transactions.",
                f"Total alerts: {len(fraud):,}; high/critical alerts: {len(high_critical):,}.",
                "Associated transaction value is review exposure, not confirmed loss or recovered funds."
            )
        else:
            print("Warning: fraud_alerts.csv lacks risk_tier; skipping fraud actions.")
    else:
        print("Warning: fraud_alerts.csv not found; skipping fraud actions.")

    # Order actions: High, Medium, Monitor
    priority_order = {"High": 0, "Medium": 1, "Monitor": 2}
    output = pd.DataFrame(rows)
    output["_priority_order"] = output["priority"].map(priority_order).fillna(3)
    output = output.sort_values(["_priority_order", "area"]).drop(columns="_priority_order")
    output.to_csv(REPORTS / "management_recommendations.csv", index=False)

    # Human-readable executive summary
    report_lines = [
        "# Domain 3 — Management Recommendations",
        "",
        "Generated from the current token KPI, fraud, segmentation and liability forecast reports.",
        "",
        "> Forecast values are directional scenarios based on limited history. Fraud alerts are investigation candidates, not confirmed fraud.",
        "",
    ]
    for i, row in output.reset_index(drop=True).iterrows():
        report_lines.extend([
            f"## {i + 1}. [{row['priority']}] {row['area']}",
            f"**Finding:** {row['finding']}",
            f"**Recommended action:** {row['recommended_action']}",
            f"**Evidence:** {row['evidence']}",
            f"**Financial impact:** {row['potential_financial_impact']}",
            "",
        ])
    (REPORTS / "management_recommendations.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print("\n========== EXECUTIVE RECOMMENDATIONS ==========")
    for _, row in output.iterrows():
        print(f"\n[{row['priority']}] {row['area']}")
        print("Finding:", row["finding"])
        print("Action:", row["recommended_action"])

    print("\nSaved:")
    print(REPORTS / "management_recommendations.csv")
    print(REPORTS / "management_recommendations.md")
    print("\nRECOMMENDATIONS ENGINE COMPLETED!")


if __name__ == "__main__":
    main()
