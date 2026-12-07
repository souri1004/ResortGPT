"""Cached loaders for what the pipelines wrote to disk (the UI never retrains anything)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from resortgpt.common.config import load_data_config, load_forecast_config, project_root

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8f98"


def forecast_dir() -> Path:
    cfg = load_forecast_config()
    return cfg.path(cfg.paths.forecast)


def reports_dir() -> Path:
    cfg = load_forecast_config()
    return cfg.path(cfg.paths.reports)


def d1_ready() -> bool:
    return (forecast_dir() / "forecast_90d.parquet").exists()


def missing_d1() -> None:
    st.info(
        "No forecast yet. Run `.\\scripts\\run.ps1 data` then `.\\scripts\\run.ps1 forecast` "
        "(or `make data forecast`)."
    )


@st.cache_data(show_spinner="Loading forecast outputs...")
def d1(path: str) -> dict[str, pd.DataFrame]:
    p = Path(path)
    names = [
        "forecast_90d",
        "channel_allocation",
        "recommended_actions",
        "staffing_weekly",
        "overbooking_plan",
        "backtest_predictions",
    ]
    out = {n: pd.read_parquet(p / f"{n}.parquet") for n in names if (p / f"{n}.parquet").exists()}
    for df in out.values():
        if "date" in df:
            df["date"] = pd.to_datetime(df["date"])
    return out


@st.cache_data(show_spinner=False)
def resorts() -> pd.DataFrame:
    from resortgpt.common.io import read_parquet

    return read_parquet(load_data_config().p.curated, "resorts")


@st.cache_data(show_spinner=False)
def holdout_actuals() -> pd.DataFrame:
    """What really happened in the forecast window (hidden truth; shown only as a check)."""
    f = load_data_config().p.labels / "holdout_daily_occupancy.parquet"
    if not f.exists():
        return pd.DataFrame()
    occ = pd.read_parquet(f)
    occ["date"] = pd.to_datetime(occ["date"])
    return occ


@st.cache_data(show_spinner=False)
def d1_metrics() -> dict:
    f = reports_dir() / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data(show_spinner=False)
def rag_eval() -> dict:
    f = project_root() / "evals" / "rag" / "results.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data(show_spinner=False)
def mlflow_runs() -> pd.DataFrame:
    """Recent MLflow runs from the local SQLite store (empty if MLflow has not run)."""
    db = project_root() / "mlruns" / "mlflow.db"
    if not db.exists():
        return pd.DataFrame()
    import sqlite3

    q = """
        select r.run_uuid, r.name as run_name, e.name as experiment, r.status,
               r.start_time, r.end_time
        from runs r join experiments e on r.experiment_id = e.experiment_id
        order by r.start_time desc limit 20"""
    with sqlite3.connect(db) as con:
        runs = pd.read_sql(q, con)
        if runs.empty:
            return runs
        ids = runs["run_uuid"].tolist()
        placeholders = ",".join("?" for _ in ids)
        m = pd.read_sql(f"select run_uuid, key, value from latest_metrics where run_uuid in ({placeholders})", con, params=ids)
    wide = m.pivot_table(index="run_uuid", columns="key", values="value").reset_index()
    runs = runs.merge(wide, on="run_uuid", how="left")
    runs["started"] = pd.to_datetime(runs["start_time"], unit="ms")
    runs["minutes"] = (runs["end_time"] - runs["start_time"]) / 60000
    return runs


def usd(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e6:
        return f"{sign}${x / 1e6:,.2f}M"
    if x >= 1e4:
        return f"{sign}${x / 1e3:,.0f}k"
    return f"{sign}${x:,.0f}"
