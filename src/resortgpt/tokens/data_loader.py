"""Domain 3 data: the token ledger and members from the shared curated layer.

Every domain reads the same cleaned tables (``python -m resortgpt.data.pipeline all``):
``token_txn``, ``members``, ``bookings``. Hidden labels in ``data/labels`` are loaded separately
and used only to score the models, never as features.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig, load_data_config, load_yaml, project_root


def load_config() -> dict:
    return load_yaml(project_root() / "configs" / "tokens.yaml")


@dataclass
class TokenData:
    tx: pd.DataFrame  # one row per ledger entry, with signed amount and running balance
    members: pd.DataFrame  # one row per member, with current balance
    bookings: pd.DataFrame
    as_of: pd.Timestamp
    dcfg: DataConfig | None = None


def load_data(cfg: dict | None = None, dcfg: DataConfig | None = None) -> TokenData:
    cfg = cfg or load_config()
    dcfg = dcfg or load_data_config()
    cur = dcfg.p.curated
    tx = pd.read_parquet(cur / "token_txn.parquet")
    members = pd.read_parquet(cur / "members.parquet")
    bookings = pd.read_parquet(
        cur / "bookings.parquet", columns=["booking_id", "member_id", "booking_date", "cancel_date", "status"]
    )
    as_of = pd.Timestamp(cfg["as_of"])
    ledger = prepare_ledger(tx, cfg, as_of, pd.Timestamp(dcfg.dates.history_start))
    return TokenData(ledger, _member_balances(members, ledger, cfg), bookings, as_of, dcfg)


def prepare_ledger(tx: pd.DataFrame, cfg: dict, as_of: pd.Timestamp, start: pd.Timestamp) -> pd.DataFrame:
    """Signed amounts and each member's balance before/after every entry."""
    te = cfg["token_economics"]
    # The wallet ledger starts with each member's opening balance at the history start; older
    # booking-linked rows sit outside it and would make balances negative.
    tx = tx[(tx["ts"] >= start) & (tx["ts"] < as_of + pd.Timedelta(days=1))].copy()
    tx["type"] = tx["type"].astype(str).str.strip().str.lower()
    sign = np.where(
        tx["type"].isin(te["inflow_types"]),
        1,
        np.where(tx["type"].isin(te["outflow_types"]) | (tx["type"] == "expire"), -1, 0),
    )
    tx["signed_rt"] = sign * tx["amount_rt"]
    tx = tx.sort_values(["member_id", "ts", "txn_id"], kind="stable").reset_index(drop=True)
    tx["balance_after"] = tx.groupby("member_id")["signed_rt"].cumsum()
    tx["balance_before"] = tx["balance_after"] - tx["signed_rt"]
    tx["is_outflow"] = tx["type"].isin(te["outflow_types"])
    tx["usd_value"] = tx["usd_value"].fillna(tx["amount_rt"] * te["usd_per_token"])
    return tx


def _member_balances(members: pd.DataFrame, tx: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    te = cfg["token_economics"]
    last = tx.groupby("member_id").agg(balance_rt=("balance_after", "last"), last_txn=("ts", "max"))
    m = members.set_index("member_id").join(last)
    m["balance_rt"] = m["balance_rt"].fillna(0).clip(lower=0)
    m["balance_usd"] = m["balance_rt"] * te["usd_per_token"]
    return m.reset_index()


def load_labels(dcfg: DataConfig | None = None) -> dict[str, pd.DataFrame]:
    """Hidden truth (scoring only)."""
    lab = (dcfg or load_data_config()).p.labels
    return {
        "fraud": pd.read_parquet(lab / "fraud_labels.parquet"),
        "personas": pd.read_parquet(lab / "member_personas.parquet"),
    }


def txn_fraud_truth(tx: pd.DataFrame, fraud: pd.DataFrame) -> pd.Series:
    """1 if a ledger entry is labelled fraud (directly, or as an earn on a farmed booking)."""
    by_txn = fraud[fraud["entity_type"] == "txn"].set_index("entity_id")["fraud_type"]
    by_booking = fraud[fraud["entity_type"] == "booking"].set_index("entity_id")["fraud_type"]
    t = tx["txn_id"].map(by_txn)
    return t.fillna(tx["booking_id"].map(by_booking))
