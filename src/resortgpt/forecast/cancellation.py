"""Booking-level cancellation risk and risk-based overbooking.

Airlines sell 105 seats on a 100-seat plane because they know who will not show up. Here every
booking on the books gets its own probability of cancelling before check-in, and the expected
cancellations per night become a safe overbooking buffer.

Training rows are *snapshots*: on date S, every booking that is on the books (booked by S, not
cancelled by S, check-in after S) is one row, labelled 1 if it cancelled before check-in.
Features describe the booking and what was known on S - lead time, how long it has been held,
days left to check-in, channel, rate plan, price vs the resort norm, stay shape, and the
member's own cancellation history up to S. When training "as of" date T only snapshots whose
outcome is known by T (check-in <= T) are used.

Overbooking buffer per night (only where the forecast says the night will be full):
cancellations X = sum of Bernoulli(p_i) over the bookings holding that night; overbook
b = floor(E[X] - z * sd[X]) so that P(X < b), the chance of having to walk a guest, stays below
``walk_risk``. A flat-rate rule (overbook the portfolio-average cancel rate) is the baseline.
"""

from __future__ import annotations

from statistics import NormalDist

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from resortgpt.common.config import CancellationModelCfg

CAT = ["channel", "payment_type", "rate_plan", "room_type", "resort"]
NUM = ["lead_at_booking", "days_held", "days_to_checkin", "nights", "guests", "adr", "adr_rel",
       "checkin_month", "checkin_dow", "is_member", "member_prev_bookings",
       "member_prev_cancels", "member_cancel_rate"]
FEATURES = NUM + CAT


def snapshot(bookings: pd.DataFrame, as_of: pd.Timestamp, max_days_ahead: int,
             resort_ids: list[str]) -> pd.DataFrame:
    """Bookings on the books at ``as_of`` with check-in within ``max_days_ahead`` days."""
    b = bookings
    alive = ((b["booking_date"] <= as_of) & (b["checkin"] > as_of)
             & (b["checkin"] <= as_of + pd.Timedelta(days=max_days_ahead))
             & (b["cancel_date"].isna() | (b["cancel_date"] > as_of)))
    s = b[alive].copy()
    s["as_of"] = as_of
    s["lead_at_booking"] = (s["checkin"] - s["booking_date"]).dt.days
    s["days_held"] = (as_of - s["booking_date"]).dt.days
    s["days_to_checkin"] = (s["checkin"] - as_of).dt.days
    s["checkin_month"] = s["checkin"].dt.month
    s["checkin_dow"] = s["checkin"].dt.day_of_week
    s["is_member"] = s["member_id"].notna().astype(int)
    norm = (b[b["booking_date"] <= as_of].groupby(["resort_id", "room_type"])["adr"].median()
            .rename("adr_norm"))
    s = s.merge(norm, left_on=["resort_id", "room_type"], right_index=True, how="left")
    s["adr_rel"] = s["adr"] / s["adr_norm"]

    # Member history known on the snapshot date (this booking excluded).
    hist = b[b["member_id"].notna() & (b["booking_date"] <= as_of)]
    n_book = hist.groupby("member_id").size()
    n_canc = hist[hist["cancel_date"] <= as_of].groupby("member_id").size()
    mid = s["member_id"]
    s["member_prev_bookings"] = (mid.map(n_book).fillna(1) - 1).where(mid.notna())
    s["member_prev_cancels"] = mid.map(n_canc).fillna(0).where(mid.notna())
    s["member_cancel_rate"] = (s["member_prev_cancels"]
                               / s["member_prev_bookings"].where(s["member_prev_bookings"] > 0))
    s["resort"] = pd.Categorical(s["resort_id"], categories=resort_ids)
    for c in CAT[:-1]:
        s[c] = s[c].astype("category")
    s["label"] = (s["status"] == "cancelled").astype(int)
    return s


def _cats(df: pd.DataFrame, ref: dict[str, list]) -> pd.DataFrame:
    for c, cats in ref.items():
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)
    return df


class CancelModel:
    def __init__(self, cfg: CancellationModelCfg, seed: int = 42):
        self.cfg = cfg
        self.model = lgb.LGBMClassifier(random_state=seed, **cfg.lightgbm)
        self.cats: dict[str, list] = {}

    def fit(self, rows: pd.DataFrame) -> CancelModel:
        self.cats = {c: sorted(rows[c].astype(str).unique()) for c in CAT}
        X = _cats(rows[FEATURES].copy(), self.cats)
        self.model.fit(X, rows["label"])
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        X = _cats(rows[FEATURES].copy(), self.cats)
        return self.model.predict_proba(X)[:, 1]

    def importance(self) -> pd.Series:
        b = self.model.booster_
        return (pd.Series(b.feature_importance("gain"), index=b.feature_name())
                .sort_values(ascending=False))


def training_rows(bookings: pd.DataFrame, as_of: pd.Timestamp, start: pd.Timestamp,
                  cfg: CancellationModelCfg, resort_ids: list[str]) -> pd.DataFrame:
    """Monthly-ish snapshots before ``as_of`` whose outcomes are known by ``as_of``."""
    known = bookings[bookings["checkin"] <= as_of]
    days = pd.date_range(start, as_of - pd.Timedelta(days=1), freq=f"{cfg.snapshot_step_days}D")
    parts = [snapshot(known, s, cfg.max_days_ahead, resort_ids) for s in days]
    return pd.concat(parts, ignore_index=True)


def fit_as_of(bookings: pd.DataFrame, as_of: pd.Timestamp, start: pd.Timestamp,
              cfg: CancellationModelCfg, resort_ids: list[str]) -> CancelModel:
    return CancelModel(cfg).fit(training_rows(bookings, as_of, start, cfg, resort_ids))


def classification_scores(y: np.ndarray, p: np.ndarray, base_rate_p: np.ndarray) -> dict[str, float]:
    return {
        "n": int(len(y)), "actual_cancel_rate": float(np.mean(y)),
        "predicted_cancel_rate": float(np.mean(p)),
        "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "auc_flat_by_channel": float(roc_auc_score(y, base_rate_p)) if 0 < y.sum() < len(y) else np.nan,
        "brier_flat_by_channel": float(brier_score_loss(y, base_rate_p)),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"bin": q, "p": p, "y": y}).groupby("bin").agg(
        bookings=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return t.round(3).reset_index().rename(columns={"bin": "risk_decile"})


def channel_base_rates(rows: pd.DataFrame) -> pd.Series:
    """The naive '10% of bookings cancel' rule, refined only by channel."""
    return rows.groupby("channel", observed=True)["label"].mean()


# ------------------------------------------------------------------------------------ overbooking
def nightly_cancellations(otb: pd.DataFrame, p: np.ndarray, start: pd.Timestamp, H: int
                          ) -> pd.DataFrame:
    """Expected cancelled room-nights per resort-night from booking-level probabilities."""
    n = otb["nights"].to_numpy()
    rep = np.repeat(np.arange(len(otb)), n)
    off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    day = (otb["checkin"].to_numpy()[rep] - np.datetime64(start, "D")).astype("timedelta64[D]") \
        .astype(int) + off
    pr = p[rep]
    df = pd.DataFrame({"resort_id": otb["resort_id"].to_numpy()[rep], "day": day, "p": pr,
                       "var": pr * (1 - pr), "otb": 1,
                       "cancelled": otb["label"].to_numpy()[rep] if "label" in otb else 0})
    df = df[(df["day"] >= 1) & (df["day"] <= H)]
    g = df.groupby(["resort_id", "day"]).agg(otb_rooms=("otb", "sum"), exp_cancel=("p", "sum"),
                                             var_cancel=("var", "sum"),
                                             actual_cancel=("cancelled", "sum")).reset_index()
    g["date"] = start + pd.to_timedelta(g["day"], unit="D")
    return g.drop(columns="day")


def overbooking_plan(nights: pd.DataFrame, cfg: CancellationModelCfg, flat_rate: float
                     ) -> pd.DataFrame:
    """``nights`` needs capacity, exp_cancel, var_cancel, otb_rooms and ``full`` (forecast full)."""
    z = NormalDist().inv_cdf(1 - cfg.walk_risk)
    cap_room = np.floor(nights["capacity"] * cfg.max_overbook_share)
    risk = np.floor(np.clip(nights["exp_cancel"] - z * np.sqrt(nights["var_cancel"]), 0, None))
    flat = np.floor(nights["otb_rooms"] * flat_rate)
    out = nights.copy()
    out["overbook_risk_based"] = np.where(nights["full"], np.minimum(risk, cap_room), 0)
    out["overbook_flat_rate"] = np.where(nights["full"], np.minimum(flat, cap_room), 0)
    return out


def replay_overbooking(buffer: pd.Series, plan: pd.DataFrame, cfg: CancellationModelCfg
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Replay a buffer of b extra bookings taken at the origin against what happened.

    * Walked guests: fewer bookings cancelled than we overbooked -> max(0, b - cancellations).
    * Extra rooms sold: rooms freed by cancellations are normally resold to later bookers, so
      overbooking only gains the units that still ended up empty (capacity - final sold), and
      only if there was demand to take them -> min(b, cancellations, empty units, lost demand).

    Returns (extra_sold, walks, net_usd) per night.
    """
    b = buffer.to_numpy(float)
    canc = plan["actual_cancel"].to_numpy(float)
    empty = np.clip(plan["capacity"] - plan["final_sold"], 0, None).to_numpy(float)
    lost = plan["lost_demand"].fillna(0).to_numpy(float)
    walks = np.clip(b - canc, 0, None)
    extra = np.minimum.reduce([b, canc, empty, lost + empty])
    v = plan["value_cash"].to_numpy(float)
    net = extra * v - walks * (v * cfg.walk_cost_adr_multiple + cfg.walk_fixed_usd)
    return extra, walks, net


def evaluate_overbooking(plan: pd.DataFrame, cfg: CancellationModelCfg, col: str) -> dict[str, float]:
    extra, walks, net = replay_overbooking(plan[col], plan, cfg)
    return {"overbooked_rooms": float(plan[col].sum()), "extra_rooms_sold": float(extra.sum()),
            "walked_guests": float(walks.sum()), "nights_with_walks": int((walks > 0).sum()),
            "net_gain_usd": float(net.sum())}
