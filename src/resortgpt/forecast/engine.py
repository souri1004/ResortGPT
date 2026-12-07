"""Forecast-and-plan steps shared by the D1 pipeline (live, at the cutoff) and the Time Machine
(replays at past dates). Everything here works "as of" a context: pass a context built from data
truncated to a past date and nothing later can leak in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import ForecastConfig
from resortgpt.forecast import allocation as A
from resortgpt.forecast import models as M
from resortgpt.forecast import recommend as REC
from resortgpt.forecast.features import Context, build_frame, feature_columns, training_origins

CHANNELS = ["exchange", "tokens", "cash"]


def as_of(curated: dict[str, pd.DataFrame], when: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """The curated tables exactly as they looked at the end of day ``when``.

    Bookings made later disappear; cancellations dated later are not yet known (the booking is
    still confirmed); daily actuals stop at ``when``.
    """
    b = curated["bookings"]
    b = b[b["booking_date"] <= when].copy()
    late = b["cancel_date"] > when
    b.loc[late, "cancel_date"] = pd.NaT
    b.loc[late, "status"] = "confirmed"
    d = curated["daily_occupancy"]
    return dict(curated, bookings=b, daily_occupancy=d[d["date"] <= when])


def fit_quantiles(train: pd.DataFrame, test: pd.DataFrame, target: str, feats: list[str],
                  fcfg: ForecastConfig, clip: tuple[float, float] | None,
                  params: dict | None = None) -> tuple[pd.DataFrame, M.QuantileGBM]:
    tr = train[train[target].notna()]
    model = M.QuantileGBM(fcfg.quantiles, params or fcfg.lightgbm, clip=clip)
    model.fit(tr[feats], tr[target])
    return model.predict(test[feats]), model


def add_point_forecasts(df: pd.DataFrame, occ: pd.DataFrame, rev: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in occ:
        df[f"occ_{c}"] = occ[c].to_numpy()
        df[f"rev_{c}"] = rev[c].to_numpy()
    df["occ_lightgbm"], df["rev_lightgbm"] = df["occ_p50"], df["rev_p50"]
    df["occ_seasonal_naive"] = M.seasonal_naive(df, "occ")
    df["rev_seasonal_naive"] = M.seasonal_naive(df, "rev")
    df["occ_pickup"] = M.pickup(df, "occ")
    df["rev_pickup"] = M.pickup(df, "rev")
    return df


def training_frame(ctx: Context, fcfg: ForecastConfig, step: int | None = None
                   ) -> tuple[pd.DataFrame, list[str]]:
    origins = training_origins(ctx, fcfg.train_origins_start, step or fcfg.origin_step_days,
                               fcfg.horizon_days)
    train = build_frame(ctx, origins, fcfg.horizon_days)
    train = train[train["y_occ"].notna()].reset_index(drop=True)
    return train, feature_columns(train, extra_unc=True)


def forecast_live(ctx: Context, train: pd.DataFrame, feats: list[str], fcfg: ForecastConfig,
                  payment_types: list[str], params: dict | None = None
                  ) -> tuple[pd.DataFrame, M.QuantileGBM]:
    """90-day forecast from the context's last day: occupancy, RevPAR and per-channel demand."""
    live = build_frame(ctx, [ctx.cutoff_day], fcfg.horizon_days)
    occ, occ_model = fit_quantiles(train, live, "y_occ", feats, fcfg, (0, 1), params)
    rev, _ = fit_quantiles(train, live, "y_revpar", feats, fcfg, (0, None), params)
    live = add_point_forecasts(live, occ, rev)
    live["capacity"] = live["room_count"]
    for p in payment_types:  # unconstrained demand per channel, in rooms
        target = "y_owner" if p == "owner" else f"y_unc_{p}"
        q, _ = fit_quantiles(train, live, target, feats, fcfg, (0, None), params)
        key = "own" if p == "owner" else p
        for c in q:
            live[f"{key}_{c}"] = q[c].to_numpy() * live["capacity"].to_numpy()
    return live, occ_model


def attach_values(live: pd.DataFrame, bookings: pd.DataFrame, when, fcfg: ForecastConfig,
                  payment_types: list[str]) -> pd.DataFrame:
    """Net value per room-night by channel (last year, same month) for each forecast night."""
    vals = A.channel_values(bookings, when, fcfg.allocation.value_window_days, payment_types)
    live = live.assign(month=live["date"].dt.month).merge(vals, on=["resort_id", "month"],
                                                          how="left")
    for p in payment_types:
        fallback = vals.groupby("resort_id")[f"value_{p}"].mean()
        live[f"value_{p}"] = live[f"value_{p}"].fillna(live["resort_id"].map(fallback)).fillna(0)
    return live


def plan(live: pd.DataFrame, fcfg: ForecastConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Channel booking limits, then pricing/promotion actions on what is left for cash."""
    alloc = A.protection_levels(live)
    exp_ex = np.minimum(live["exchange_p50"], alloc["release_exchange"])
    exp_tok = np.minimum(live["tokens_p50"], np.clip(alloc["release_tokens"] - exp_ex, 0, None))
    live = live.assign(cash_room=np.clip(live["capacity"] - alloc["owner_hold"] - exp_ex - exp_tok,
                                         0, None))
    return live, alloc, REC.nightly_actions(live, fcfg.recommendations)
