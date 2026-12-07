"""Channel allocation: how many units to release to each channel per resort-night.

Value to GRI per room-night differs a lot by channel (see docs/ASSUMPTIONS.md section 4a):
cash > tokens > exchange, and owner stays are contractual. Exchange and token guests book months
ahead, so with first-come-first-served they fill peak nights before the more valuable cash
guests arrive.

Protection levels follow Littlewood's rule (EMSR-b for the nested exchange limit): hold back
y units for the higher-value class where P(high-value demand > y) = v_low / v_high. The demand
distributions come from the unconstrained per-channel quantile forecasts (normal approximation
fitted to P10/P50/P90).

Output per resort-night:
* ``owner_hold``      - forecast owner stays (always honoured)
* ``protect_cash``    - units kept for cash guests (closed to tokens and exchange)
* ``release_tokens``  - booking limit for tokens + exchange together (nested)
* ``release_exchange``- booking limit for exchange
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

Z90 = NormalDist().inv_cdf(0.9)


def channel_values(bookings: pd.DataFrame, cutoff, window_days: int,
                   payment_types: list[str]) -> pd.DataFrame:
    """Net value per room-night by resort x month x payment type over the last ``window_days``."""
    cut = pd.Timestamp(cutoff)
    b = bookings[(bookings["status"] == "confirmed") & (bookings["checkin"] <= cut)
                 & (bookings["checkin"] > cut - pd.Timedelta(days=window_days))]
    b = b.assign(month=b["checkin"].dt.month)
    by_month = (b.groupby(["resort_id", "month", "payment_type"])[["net_revenue", "nights"]].sum())
    by_resort = (b.groupby(["resort_id", "payment_type"])[["net_revenue", "nights"]].sum())
    v_m = (by_month["net_revenue"] / by_month["nights"]).unstack("payment_type")
    v_r = (by_resort["net_revenue"] / by_resort["nights"]).unstack("payment_type")
    out = v_m.reset_index().merge(v_r.reset_index(), on="resort_id", suffixes=("", "_resort"))
    for p in payment_types:
        if p not in out:
            out[p] = np.nan
        out[f"value_{p}"] = out[p].fillna(out.get(f"{p}_resort", 0.0)).fillna(0.0)
    return out[["resort_id", "month", *[f"value_{p}" for p in payment_types]]]


def _sd(p10: np.ndarray, p90: np.ndarray) -> np.ndarray:
    return np.maximum((p90 - p10) / (2 * Z90), 0.5)


def _protect(mu: np.ndarray, sd: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Littlewood: y = F^-1(1 - v_low / v_high) under N(mu, sd)."""
    q = np.clip(1.0 - ratio, 0.001, 0.999)
    z = np.array([NormalDist().inv_cdf(x) for x in q])
    return np.clip(mu + sd * z, 0, None)


def protection_levels(fc: pd.DataFrame) -> pd.DataFrame:
    """``fc`` needs capacity, own_p50, {exchange,tokens,cash}_{p10,p50,p90}, value_{...}."""
    cap = fc["capacity"].to_numpy(float)
    avail = np.clip(cap - np.round(fc["own_p50"].to_numpy()), 0, None)
    mu = {p: fc[f"{p}_p50"].to_numpy(float) for p in ["exchange", "tokens", "cash"]}
    sd = {p: _sd(fc[f"{p}_p10"].to_numpy(float), fc[f"{p}_p90"].to_numpy(float))
          for p in ["exchange", "tokens", "cash"]}
    v = {p: np.maximum(fc[f"value_{p}"].to_numpy(float), 1e-6) for p in ["exchange", "tokens", "cash"]}

    y_cash = np.minimum(_protect(mu["cash"], sd["cash"], v["tokens"] / v["cash"]), avail)
    mu_ct = mu["cash"] + mu["tokens"]
    sd_ct = np.sqrt(sd["cash"] ** 2 + sd["tokens"] ** 2)
    v_ct = (v["cash"] * mu["cash"] + v["tokens"] * mu["tokens"]) / np.maximum(mu_ct, 1e-6)
    y_ct = np.minimum(np.maximum(_protect(mu_ct, sd_ct, v["exchange"] / v_ct), y_cash), avail)

    out = fc[["resort_id", "date", "capacity"]].copy()
    out["owner_hold"] = cap - avail
    out["protect_cash"] = np.round(y_cash)
    out["release_tokens"] = np.round(avail - y_cash)        # tokens + exchange combined (nested)
    out["release_exchange"] = np.round(avail - y_ct)
    for p in ["exchange", "tokens", "cash"]:
        out[f"demand_{p}_p50"] = np.round(mu[p], 1)
    return out


def simulate(capacity: np.ndarray, owner: np.ndarray, demand: dict[str, np.ndarray],
             values: dict[str, np.ndarray], limits: pd.DataFrame | None, policy: str
             ) -> dict[str, np.ndarray]:
    """Served room-nights per channel under a policy, given (true) unconstrained demand.

    Exchange and token guests book first, cash last (the booking-lead order in the data).
    * ``fcfs``      - no limits (what happened)
    * ``protect``   - booking limits from ``protection_levels``
    * ``hindsight`` - perfect knowledge: serve the highest value first (upper bound)
    """
    avail = np.clip(capacity - owner, 0, None)
    if policy == "hindsight":
        cash = np.minimum(demand["cash"], avail)
        tok = np.minimum(demand["tokens"], avail - cash)
        ex = np.minimum(demand["exchange"], avail - cash - tok)
    else:
        lim_ex = avail if policy == "fcfs" else np.minimum(limits["release_exchange"].to_numpy(), avail)
        lim_tok = avail if policy == "fcfs" else np.minimum(limits["release_tokens"].to_numpy(), avail)
        ex = np.minimum(demand["exchange"], lim_ex)
        tok = np.clip(np.minimum(demand["tokens"], lim_tok - ex), 0, None)
        cash = np.clip(np.minimum(demand["cash"], avail - ex - tok), 0, None)
    served = {"exchange": ex, "tokens": tok, "cash": cash}
    served["value"] = sum(served[p] * values[p] for p in ["exchange", "tokens", "cash"])
    return served
