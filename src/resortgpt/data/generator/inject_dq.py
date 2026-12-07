"""Inject realistic data-quality problems into the raw extracts.

Every corrupted record is logged in a *manifest* (table, issue, record_id). The cleaning
pipeline never reads the manifest; it is only used afterwards to prove that each injected
issue was detected and fixed.

Fraud rows are never corrupted, so fraud labels always point at real records.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig

ISO = "%Y-%m-%d"
DAYFIRST = "%d/%m/%Y"


def _fmt(s: pd.Series, fmt: str = ISO) -> pd.Series:
    return s.dt.strftime(fmt).astype(object).where(s.notna(), None)


def _carve(pool: np.ndarray, sizes: dict[str, int]) -> dict[str, np.ndarray]:
    """Split a shuffled index pool into disjoint chunks, one per issue."""
    out, pos = {}, 0
    for name, k in sizes.items():
        out[name] = pool[pos:pos + k]
        pos += k
    out["_untouched"] = pool[pos:]
    return out


def inject_bookings(
    df: pd.DataFrame, cfg: DataConfig, rng: np.random.Generator, outage_resort: str
) -> tuple[pd.DataFrame, list[dict]]:
    dq = cfg.data_quality.bookings
    manifest: list[dict] = []
    df = df.reset_index(drop=True).copy()

    # PMS outage: every booking touching the window at one resort is missing from the feed.
    o = cfg.data_quality.outage
    o_start = pd.Timestamp(o.start)
    o_end = o_start + pd.Timedelta(days=o.days)
    lost = ((df["resort_id"] == outage_resort) & (df["checkin"] < o_end)
            & (df["checkout"] > o_start) & df["_fraud_type"].isna())
    df = df[~lost].reset_index(drop=True)
    for d in pd.date_range(o_start, o_end - pd.Timedelta(days=1)):
        manifest.append(dict(table="daily_occupancy", issue="outage",
                             record_id=f"{outage_resort}|{d.date()}"))

    n = len(df)
    eligible = np.flatnonzero(df["_fraud_type"].isna().to_numpy())
    pool = rng.permutation(eligible)
    per_row = ["missing_adr", "checkout_before_checkin", "negative_adr", "adr_typo_x100",
               "mixed_date_format", "messy_categories", "orphan_resort_id"]
    chunks = _carve(pool, {k: int(round(dq[k] * n)) for k in per_row})

    raw = df.drop(columns=["_fraud_type"]).copy()
    for col in ["booking_date", "checkin", "checkout", "cancel_date"]:
        raw[col] = _fmt(raw[col])
    raw["adr"] = raw["adr"].astype(float)

    c = chunks["missing_adr"]
    raw.loc[c, "adr"] = np.nan
    c = chunks["checkout_before_checkin"]
    raw.loc[c, ["checkin", "checkout"]] = raw.loc[c, ["checkout", "checkin"]].to_numpy()
    c = chunks["negative_adr"]
    raw.loc[c, "adr"] = -raw.loc[c, "adr"]
    c = chunks["adr_typo_x100"]
    raw.loc[c, "adr"] = raw.loc[c, "adr"] * 100
    c = chunks["mixed_date_format"]
    for col in ["booking_date", "checkin", "checkout"]:
        raw.loc[c, col] = _fmt(df.loc[c, col], DAYFIRST)
    c = chunks["messy_categories"]
    raw.loc[c, "channel"] = "  " + raw.loc[c, "channel"].str.upper() + " "
    raw.loc[c, "room_type"] = raw.loc[c, "room_type"].str.upper() + " "
    c = chunks["orphan_resort_id"]
    raw.loc[c, "resort_id"] = "R999"
    raw["revenue"] = (raw["adr"] * raw["nights"]).round(2)

    for issue in per_row:
        manifest += [dict(table="bookings", issue=issue, record_id=b)
                     for b in raw.loc[chunks[issue], "booking_id"]]

    # Duplicates are copies of untouched rows.
    untouched = chunks["_untouched"]
    k_exact = int(round(dq["exact_duplicate"] * n))
    k_near = int(round(dq["near_duplicate"] * n))
    exact_src = untouched[:k_exact]
    member_rows = untouched[k_exact:][raw.loc[untouched[k_exact:], "member_id"].notna().to_numpy()]
    near_src = member_rows[:k_near]
    exact = raw.loc[exact_src].copy()
    near = raw.loc[near_src].copy()
    near["booking_id"] = [f"B9{i:07d}" for i in range(1, len(near) + 1)]
    manifest += [dict(table="bookings", issue="exact_duplicate", record_id=b)
                 for b in exact["booking_id"]]
    manifest += [dict(table="bookings", issue="near_duplicate", record_id=b)
                 for b in near["booking_id"]]

    raw = pd.concat([raw, exact, near], ignore_index=True)
    raw = raw.iloc[rng.permutation(len(raw))].reset_index(drop=True)
    return raw, manifest


def inject_token_txn(
    df: pd.DataFrame, cfg: DataConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    dq = cfg.data_quality.token_txn
    manifest: list[dict] = []
    raw = df.drop(columns=["_fraud_type"]).reset_index(drop=True).copy()
    n = len(raw)
    clean_rows = df["_fraud_type"].isna().to_numpy()
    member_rows = clean_rows & (raw["channel"] != "system").to_numpy()

    miss = rng.permutation(np.flatnonzero(member_rows))[: int(round(dq["missing_ip_country"] * n))]
    raw.loc[miss, "ip_country"] = None
    rest = np.setdiff1d(np.flatnonzero(clean_rows), miss)
    rest = rng.permutation(rest)
    k_type = int(round(dq["messy_type"] * n))
    messy = rest[:k_type]
    raw.loc[messy, "type"] = " " + raw.loc[messy, "type"].str.upper()
    dup_src = rest[k_type:k_type + int(round(dq["exact_duplicate"] * n))]

    raw["ts"] = raw["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    manifest += [dict(table="token_txn", issue="missing_ip_country", record_id=t)
                 for t in raw.loc[miss, "txn_id"]]
    manifest += [dict(table="token_txn", issue="messy_type", record_id=t)
                 for t in raw.loc[messy, "txn_id"]]
    dups = raw.loc[dup_src].copy()
    manifest += [dict(table="token_txn", issue="exact_duplicate", record_id=t)
                 for t in dups["txn_id"]]
    raw = pd.concat([raw, dups], ignore_index=True)
    raw = raw.iloc[rng.permutation(len(raw))].reset_index(drop=True)
    return raw, manifest


def inject_members(
    df: pd.DataFrame, cfg: DataConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    raw = df.reset_index(drop=True).copy()
    k = int(round(cfg.data_quality.members["missing_age_band"] * len(raw)))
    idx = rng.permutation(len(raw))[:k]
    raw.loc[idx, "age_band"] = None
    raw["join_date"] = _fmt(raw["join_date"])
    manifest = [dict(table="members", issue="missing_age_band", record_id=m)
                for m in raw.loc[idx, "member_id"]]
    return raw, manifest
