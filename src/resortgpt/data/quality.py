"""Data cleaning: detect and fix data-quality issues, one explicit rule per issue.

Every rule returns the ids it touched, so the report can reconcile detected issues
against what was injected. **The cleaner never reads the manifest or fraud labels** -
it only uses rules a data engineer could write against real data.

Fraud is intentionally *not* handled here: fraudulent records are valid-looking data and
are left for the D3 detection models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from resortgpt.data.schemas import DT

BOOKING_KEY = ["member_id", "resort_id", "booking_date", "checkin", "checkout", "room_type"]


@dataclass
class Step:
    table: str
    issue: str
    action: str
    record_ids: list[str] = field(default_factory=list)

    @property
    def detected(self) -> int:
        return len(self.record_ids)


def _ids(df: pd.DataFrame, mask: pd.Series | np.ndarray, id_col: str) -> list[str]:
    return df.loc[mask, id_col].astype(str).tolist()


def _norm(s: pd.Series) -> pd.Series:
    return s.str.strip().str.lower()


def parse_dates_mixed(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse ISO dates, falling back to day-first DD/MM/YYYY (legacy export format).

    Returns (parsed, used_fallback_mask).
    """
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    alt = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    used = iso.isna() & alt.notna()
    return iso.fillna(alt).astype(DT), used


# ---------------------------------------------------------------------------------------
# Bookings
# ---------------------------------------------------------------------------------------
def clean_bookings(raw: pd.DataFrame, resorts: pd.DataFrame) -> tuple[pd.DataFrame, list[Step]]:
    df = raw.copy()
    steps: list[Step] = []

    # 1. Category hygiene (whitespace / casing)
    messy = pd.Series(False, index=df.index)
    for col in ["channel", "payment_type", "room_type", "rate_plan", "status"]:
        clean = _norm(df[col])
        messy |= df[col].notna() & (clean != df[col])
        df[col] = clean
    steps.append(Step("bookings", "messy_categories", "strip + lowercase", _ids(df, messy, "booking_id")))

    # 2. Mixed date formats
    fallback = pd.Series(False, index=df.index)
    for col in ["booking_date", "checkin", "checkout", "cancel_date"]:
        df[col], used = parse_dates_mixed(df[col])
        fallback |= used
    steps.append(Step("bookings", "mixed_date_format", "parse DD/MM/YYYY fallback",
                      _ids(df, fallback, "booking_id")))
    bad_dates = df[["booking_date", "checkin", "checkout"]].isna().any(axis=1)
    steps.append(Step("bookings", "unparseable_dates", "drop row", _ids(df, bad_dates, "booking_id")))
    df = df[~bad_dates]

    for col in ["nights", "guests", "tokens_redeemed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in ["adr", "revenue"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    # 3. Referential integrity
    orphan = ~df["resort_id"].isin(resorts["resort_id"])
    steps.append(Step("bookings", "orphan_resort_id", "drop row (unknown resort)",
                      _ids(df, orphan, "booking_id")))
    df = df[~orphan]

    # 4. Exact duplicates
    dup = df.duplicated(keep="first")
    steps.append(Step("bookings", "exact_duplicate", "drop", _ids(df, dup, "booking_id")))
    df = df[~dup]

    # 5. Near duplicates: same business key, different booking_id (double submit)
    df = df.sort_values("booking_id")
    near = df["member_id"].notna() & df.duplicated(subset=BOOKING_KEY, keep="first")
    steps.append(Step("bookings", "near_duplicate", "drop, keep earliest booking_id",
                      _ids(df, near, "booking_id")))
    df = df[~near]

    # 6. Swapped check-in / check-out
    swapped = df["checkout"] < df["checkin"]
    steps.append(Step("bookings", "checkout_before_checkin", "swap dates",
                      _ids(df, swapped, "booking_id")))
    df.loc[swapped, ["checkin", "checkout"]] = df.loc[swapped, ["checkout", "checkin"]].to_numpy()

    # 7. Negative ADR (sign error in the source system)
    neg = df["adr"] < 0
    steps.append(Step("bookings", "negative_adr", "absolute value", _ids(df, neg, "booking_id")))
    df.loc[neg, "adr"] = df.loc[neg, "adr"].abs()

    # 8. Missing ADR (record before outlier nulling so the two issues stay separate)
    missing = df["adr"].isna()

    # 9. ADR typos (x100): > 10x the resort/room-type median
    med = df.groupby(["resort_id", "room_type"])["adr"].transform("median")
    typo = df["adr"] > 10 * med
    steps.append(Step("bookings", "adr_typo_x100", "set to null, then impute",
                      _ids(df, typo, "booking_id")))
    df.loc[typo, "adr"] = np.nan

    # 10. Impute ADR: resort x room_type x check-in month median, fallback resort x room_type
    month = df["checkin"].dt.month
    m1 = df.groupby([df["resort_id"], df["room_type"], month])["adr"].transform("median")
    m2 = df.groupby(["resort_id", "room_type"])["adr"].transform("median")
    steps.append(Step("bookings", "missing_adr", "impute median (resort, room, month)",
                      _ids(df, missing, "booking_id")))
    df["adr"] = df["adr"].fillna(m1).fillna(m2).round(2)

    # 11. Derived fields recomputed from source of truth
    df["nights"] = (df["checkout"] - df["checkin"]).dt.days.astype(int)
    df["guests"] = df["guests"].astype(int)
    df["tokens_redeemed"] = df["tokens_redeemed"].astype(int)
    df["revenue"] = (df["adr"] * df["nights"]).round(2)
    df = df.sort_values("booking_id").reset_index(drop=True)
    return df, steps


# ---------------------------------------------------------------------------------------
# Token transactions
# ---------------------------------------------------------------------------------------
def clean_token_txn(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[Step]]:
    df = raw.copy()
    steps: list[Step] = []
    clean_type = _norm(df["type"])
    messy = clean_type != df["type"]
    steps.append(Step("token_txn", "messy_type", "strip + lowercase", _ids(df, messy, "txn_id")))
    df["type"] = clean_type

    dup = df.duplicated(keep="first")
    steps.append(Step("token_txn", "exact_duplicate", "drop", _ids(df, dup, "txn_id")))
    df = df[~dup]

    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S").astype(DT)
    df["amount_rt"] = pd.to_numeric(df["amount_rt"]).astype(int)
    df["usd_value"] = pd.to_numeric(df["usd_value"]).astype(float)

    no_ip = (df["channel"] != "system") & df["ip_country"].isna()
    steps.append(Step("token_txn", "missing_ip_country", "fill 'UNKNOWN' (kept as a signal)",
                      _ids(df, no_ip, "txn_id")))
    df.loc[no_ip, "ip_country"] = "UNKNOWN"
    df = df.sort_values("txn_id").reset_index(drop=True)
    return df, steps


# ---------------------------------------------------------------------------------------
# Master / reference tables
# ---------------------------------------------------------------------------------------
def clean_members(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[Step]]:
    df = raw.copy()
    missing = df["age_band"].isna()
    steps = [Step("members", "missing_age_band", "fill 'unknown'", _ids(df, missing, "member_id"))]
    df["age_band"] = df["age_band"].fillna("unknown")
    df["join_date"], _ = parse_dates_mixed(df["join_date"])
    for col in ["ownership_points", "ownership_week", "weeks_owned"]:
        df[col] = pd.to_numeric(df[col]).astype(int)
    return df, steps


def clean_resorts(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["room_count"] = pd.to_numeric(df["room_count"]).astype(int)
    for col in ["lat", "lon"]:
        df[col] = pd.to_numeric(df[col]).astype(float)
    return df


def clean_calendar(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").astype(DT)
    for col in ["is_holiday", "school_break"]:
        df[col] = df[col].astype(str).str.lower().map({"true": True, "false": False}).astype(bool)
    return df


def clean_exchanges(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in ["request_date", "travel_week_start"]:
        df[col] = pd.to_datetime(df[col], format="%Y-%m-%d").astype(DT)
    for col in ["ownership_week", "fee_rt"]:
        df[col] = pd.to_numeric(df[col]).astype(int)
    return df


def clean_loyalty(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d").astype(DT)
    df["points"] = pd.to_numeric(df["points"]).astype(int)
    return df


# ---------------------------------------------------------------------------------------
# Daily occupancy: outage detection
# ---------------------------------------------------------------------------------------
def flag_outages(
    daily: pd.DataFrame, min_run: int = 3, min_typical_occ: float = 0.3, margin_days: int = 14
) -> tuple[pd.DataFrame, Step]:
    """Flag runs of >= ``min_run`` zero-sale days at resorts that are normally busy.

    A resort with median occupancy above ``min_typical_occ`` never genuinely sells zero
    rooms for days on end - that is a feed outage. Days within ``margin_days`` of an outage
    are flagged ``is_outage_adjacent`` because stays spanning the outage are also missing.
    Flagged days are excluded from model training, never imputed silently.
    """
    df = daily.sort_values(["resort_id", "date"]).reset_index(drop=True)
    df["is_outage"] = False
    df["is_outage_adjacent"] = False
    for _, g in df.groupby("resort_id"):
        if g["occupancy"].median() <= min_typical_occ:
            continue
        zero = (g["rooms_sold"] == 0).to_numpy()
        run_id = np.cumsum(np.r_[True, zero[1:] != zero[:-1]])
        run_len = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
        out = zero & (run_len >= min_run)
        if not out.any():
            continue
        idx = g.index.to_numpy()
        df.loc[idx[out], "is_outage"] = True
        dates = g["date"].to_numpy()
        o_dates = dates[out]
        near = np.zeros(len(g), dtype=bool)
        lo, hi = o_dates.min(), o_dates.max()
        span = np.timedelta64(margin_days, "D")
        near |= (dates >= lo - span) & (dates <= hi + span) & ~out
        df.loc[idx[near], "is_outage_adjacent"] = True
    ids = (df.loc[df["is_outage"], "resort_id"] + "|"
           + df.loc[df["is_outage"], "date"].dt.strftime("%Y-%m-%d")).tolist()
    return df, Step("daily_occupancy", "outage", "flag (excluded from training)", ids)


# ---------------------------------------------------------------------------------------
# Naive load (for "before cleaning" schema validation)
# ---------------------------------------------------------------------------------------
NAIVE_TYPES: dict[str, dict[str, str]] = {
    "bookings": {"booking_date": "date", "checkin": "date", "checkout": "date",
                 "cancel_date": "date", "nights": "int", "guests": "int", "adr": "float",
                 "tokens_redeemed": "int",
                 "revenue": "float"},
    "token_txn": {"ts": "datetime", "amount_rt": "int", "usd_value": "float"},
    "members": {"join_date": "date", "ownership_points": "int", "ownership_week": "int",
                "weeks_owned": "int"},
}


def naive_load(name: str, raw: pd.DataFrame) -> pd.DataFrame:
    """Type-cast a raw table the way a quick script would (ISO only, coerce errors)."""
    df = raw.copy()
    for col, kind in NAIVE_TYPES.get(name, {}).items():
        if kind == "date":
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d", errors="coerce").astype(DT)
        elif kind == "datetime":
            df[col] = pd.to_datetime(df[col], format="%Y-%m-%d %H:%M:%S",
                                     errors="coerce").astype(DT)
        elif kind == "int":
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df
