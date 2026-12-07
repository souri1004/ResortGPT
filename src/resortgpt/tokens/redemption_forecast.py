"""Monthly Resort Token redemption and liability forecasting for Domain 3."""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data_loader import load_data, clean_data

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"

TYPE_COLUMNS = {
    "earn": "earned_rt",
    "purchase": "purchased_rt",
    "redeem": "redeemed_rt",
    "partner_transfer": "partner_transfers_rt",
    "exchange": "exchanged_rt",
    "expire": "expired_rt",
}



def build_monthly_table(tx: pd.DataFrame) -> pd.DataFrame:
    """Aggregate deduplicated transactions into a continuous monthly series."""
    data = tx.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp", "token_amount"])
    data["month"] = data["timestamp"].dt.to_period("M").dt.to_timestamp()

    monthly = data.pivot_table(
        index="month",
        columns="txn_type",
        values="token_amount",
        aggfunc="sum",
        fill_value=0,
    )

    for txn_type in TYPE_COLUMNS:
        if txn_type not in monthly.columns:
            monthly[txn_type] = 0.0

    month_index = pd.date_range(
        monthly.index.min(), monthly.index.max(), freq="MS"
    )
    monthly = monthly.reindex(month_index, fill_value=0)
    monthly.index.name = "month"

    for txn_type, output_col in TYPE_COLUMNS.items():
        monthly[output_col] = monthly[txn_type].astype(float)

    monthly["issued_rt"] = (
        monthly["earned_rt"] + monthly["purchased_rt"]
    )
    monthly["consumed_rt"] = (
        monthly["redeemed_rt"]
        + monthly["partner_transfers_rt"]
        + monthly["exchanged_rt"]
    )
    monthly["net_flow_rt"] = (
        monthly["issued_rt"]
        - monthly["consumed_rt"]
        - monthly["expired_rt"]
    )

    return monthly[[
        "earned_rt", "purchased_rt", "issued_rt", "redeemed_rt",
        "partner_transfers_rt", "exchanged_rt", "expired_rt",
        "consumed_rt", "net_flow_rt"
    ]]


def seasonal_naive_forecast(series: pd.Series, steps: int) -> pd.Series:
    """Repeat the most recent 12-month seasonal pattern."""
    if len(series) < 12:
        raise ValueError("At least 12 months are needed for seasonal-naive forecasting.")

    values = np.resize(series.iloc[-12:].to_numpy(dtype=float), steps)
    future_index = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1),
        periods=steps,
        freq="MS",
    )
    return pd.Series(np.maximum(values, 0), index=future_index)


def holt_winters_forecast(series: pd.Series, steps: int) -> pd.Series:
    """Fit additive trend and annual seasonality with explicit initialization."""
    series = series.astype(float).asfreq("MS", fill_value=0)
    if len(series) < 12:
        raise ValueError("At least 12 monthly observations are required.")

    first_year = series.iloc[:12].to_numpy(dtype=float)
    initial_level = float(np.mean(first_year))
    initial_seasonal = first_year - initial_level

    if len(series) > 12:
        year_over_year_changes = (
            series.iloc[12:].to_numpy(dtype=float)
            - series.iloc[:-12].to_numpy(dtype=float)
        )
        initial_trend = float(np.mean(year_over_year_changes) / 12)
    else:
        initial_trend = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=12,
            initialization_method="known",
            initial_level=initial_level,
            initial_trend=initial_trend,
            initial_seasonal=initial_seasonal,
        )
        fitted = model.fit(optimized=True, remove_bias=False)
        prediction = fitted.forecast(steps)

    prediction = np.maximum(np.asarray(prediction, dtype=float), 0)
    future_index = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1),
        periods=steps,
        freq="MS",
    )
    return pd.Series(prediction, index=future_index)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.sum(np.abs(actual))
    if denominator == 0:
        return float("nan")
    return float(np.sum(np.abs(actual - predicted)) / denominator)


def rolling_backtest(series: pd.Series) -> pd.DataFrame:
    """Compare seasonal-naive and Holt-Winters over expanding 3-month folds."""
    rows = []
    # Four sequential validation windows where data permits.
    for train_end in (12, 15, 18, 21):
        if train_end + 3 > len(series):
            continue

        train = series.iloc[:train_end]
        actual = series.iloc[train_end:train_end + 3]

        predictions = {}
        try:
            predictions["Holt-Winters"] = holt_winters_forecast(train, 3)
        except Exception:
            predictions["Holt-Winters"] = None

        try:
            predictions["Seasonal Naive"] = seasonal_naive_forecast(train, 3)
        except Exception:
            predictions["Seasonal Naive"] = None

        for model_name, prediction in predictions.items():
            if prediction is None:
                continue
            for date, actual_value in actual.items():
                rows.append({
                    "fold_train_through": train.index[-1].strftime("%Y-%m"),
                    "month": date.strftime("%Y-%m"),
                    "model": model_name,
                    "actual_redeemed_rt": float(actual_value),
                    "predicted_redeemed_rt": float(prediction.loc[date]),
                    "absolute_error_rt": abs(float(actual_value) - float(prediction.loc[date])),
                })

    return pd.DataFrame(rows)


def main():
    REPORTS.mkdir(exist_ok=True)

    print("Loading transaction and customer data...")
    data = load_data()
    cleaned = clean_data(data)
    tx = cleaned[0].copy()
    customers = cleaned[1].copy()

    monthly = build_monthly_table(tx)
    if len(monthly) < 15:
        raise ValueError(
            f"Only {len(monthly)} months found. At least 15 are recommended "
            "for the rolling evaluation and annual seasonality."
        )

    # Use the redemption series to select the forecasting approach.
    redemption_series = monthly["redeemed_rt"]
    backtest = rolling_backtest(redemption_series)
    if backtest.empty:
        raise ValueError("Backtest could not be created from the available history.")

    score_rows = []
    for model_name, group in backtest.groupby("model"):
        score_rows.append({
            "model": model_name,
            "WAPE": wape(
                group["actual_redeemed_rt"].to_numpy(),
                group["predicted_redeemed_rt"].to_numpy(),
            ),
        })
    model_scores = pd.DataFrame(score_rows)
    model_scores["WAPE_percent"] = model_scores["WAPE"] * 100
    valid_scores = model_scores.dropna(subset=["WAPE"])
    if valid_scores.empty:
        raise ValueError("No valid forecasting model scores were produced.")
    selected_model = valid_scores.sort_values("WAPE").iloc[0]["model"]

    print("\n========== REDEMPTION MODEL EVALUATION ==========")
    print(model_scores[["model", "WAPE_percent"]].round(2).to_string(index=False))
    print("Selected model:", selected_model)

    # Forecast each token flow component using the selected redemption method.
    forecast_components = [
        "earned_rt", "purchased_rt", "redeemed_rt",
        "partner_transfers_rt", "exchanged_rt", "expired_rt"
    ]
    horizon = 12
    forecast_parts = {}

    for col in forecast_components:
        series = monthly[col].astype(float)
        if selected_model == "Holt-Winters":
            try:
                pred = holt_winters_forecast(series, horizon)
            except Exception:
                pred = seasonal_naive_forecast(series, horizon)
        else:
            pred = seasonal_naive_forecast(series, horizon)
        forecast_parts[col] = pred

    forecast = pd.DataFrame(forecast_parts)
    forecast["issued_rt"] = forecast["earned_rt"] + forecast["purchased_rt"]
    forecast["consumed_rt"] = (
        forecast["redeemed_rt"]
        + forecast["partner_transfers_rt"]
        + forecast["exchanged_rt"]
    )
    forecast["net_flow_rt"] = (
        forecast["issued_rt"]
        - forecast["consumed_rt"]
        - forecast["expired_rt"]
    )

    # Liability starts from the customer balance snapshot, then applies
    # projected token issuance, usage, transfers, exchanges, and expiry.
    token_value = 0.05
    current_liability_rt = float(customers["current_token_balance"].sum())
    forecast["projected_liability_rt"] = (
        current_liability_rt + forecast["net_flow_rt"].cumsum()
    ).clip(lower=0)
    forecast["projected_liability_usd"] = (
        forecast["projected_liability_rt"] * token_value
    )

    forecast.insert(
        0, "month", forecast.index.strftime("%Y-%m")
    )
    forecast.reset_index(drop=True, inplace=True)

    # Save data products.
    monthly_out = monthly.copy()
    monthly_out.insert(0, "month", monthly_out.index.strftime("%Y-%m"))
    monthly_out.reset_index(drop=True, inplace=True)
    monthly_out.to_csv(REPORTS / "monthly_token_flows.csv", index=False)
    backtest.to_csv(REPORTS / "redemption_backtest_predictions.csv", index=False)
    model_scores.to_csv(REPORTS / "redemption_model_evaluation.csv", index=False)
    forecast.to_csv(REPORTS / "redemption_liability_forecast.csv", index=False)

    metadata = {
        "history_start": monthly.index.min().strftime("%Y-%m"),
        "history_end": monthly.index.max().strftime("%Y-%m"),
        "observations_monthly": int(len(monthly)),
        "selected_model": str(selected_model),
        "validation_folds": int(backtest["fold_train_through"].nunique()),
        "validation_months": int(len(backtest[backtest["model"] == selected_model])),
        "current_liability_rt": current_liability_rt,
        "current_liability_usd": current_liability_rt * token_value,
        "token_usd_value": token_value,
        "note": "12-month projection is directional because only about two years of monthly history are available."
    }
    with open(REPORTS / "redemption_forecast_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== DATA PERIOD ==========")
    print(f"History: {metadata['history_start']} to {metadata['history_end']}")
    print("Monthly observations:", len(monthly))
    print("Current customer-balance liability:", f"{current_liability_rt:,.0f} RT")
    print("Current liability USD:", f"${current_liability_rt * token_value:,.2f}")

    print("\n========== NEXT 3 MONTHS ==========")
    print(forecast.head(3)[[
        "month", "redeemed_rt", "issued_rt", "net_flow_rt",
        "projected_liability_rt", "projected_liability_usd"
    ]].round(0).to_string(index=False))

    print("\n========== 12-MONTH LIABILITY OUTLOOK ==========")
    print(forecast.tail(1)[[
        "month", "redeemed_rt", "issued_rt", "net_flow_rt",
        "projected_liability_rt", "projected_liability_usd"
    ]].round(0).to_string(index=False))

    print("\nReports saved in:", REPORTS)
    print("REDEMPTION AND LIABILITY FORECAST COMPLETED!")


if __name__ == "__main__":
    main()
