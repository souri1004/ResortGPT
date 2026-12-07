"""Forecast accuracy metrics.

Occupancy errors are measured in room-nights (occupancy x capacity) so big resorts weigh more:

* WAPE      = sum |forecast - actual| / sum actual       (headline metric)
* MAPE      = mean |forecast - actual| / actual over resort-days with actual > 0
* bias      = sum (forecast - actual) / sum actual       (+ = over-forecast)
* coverage  = share of actuals inside the P10-P90 band   (target ~80%)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def score(actual: np.ndarray, pred: np.ndarray, weight: np.ndarray | None = None,
          lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, float]:
    a, f = np.asarray(actual, float), np.asarray(pred, float)
    w = np.ones_like(a) if weight is None else np.asarray(weight, float)
    ok = ~np.isnan(a) & ~np.isnan(f)
    a, f, w = a[ok], f[ok], w[ok]
    tot = np.sum(a * w)
    pos = a > 0
    out = {
        "wape": float(np.sum(np.abs(f - a) * w) / tot) if tot else np.nan,
        "mape": float(np.mean(np.abs(f[pos] - a[pos]) / a[pos])) if pos.any() else np.nan,
        "bias": float(np.sum((f - a) * w) / tot) if tot else np.nan,
        "n": int(ok.sum()),
    }
    if lo is not None and hi is not None:
        lo_, hi_ = np.asarray(lo, float)[ok], np.asarray(hi, float)[ok]
        out["coverage_p10_p90"] = float(np.mean((a >= lo_) & (a <= hi_)))
    return out


def score_frame(df: pd.DataFrame, actual: str, preds: dict[str, str], weight: str | None,
                band: tuple[str, str] | None = None, band_model: str = "lightgbm",
                group: str | None = None) -> pd.DataFrame:
    """Score several prediction columns, optionally per group (e.g. horizon bucket)."""
    rows = []
    groups = [(None, df)] if group is None else list(df.groupby(group, observed=True))
    for g, part in groups:
        for model, col in preds.items():
            if col not in part:
                continue
            lo = hi = None
            if band is not None and model == band_model:
                lo, hi = part[band[0]].to_numpy(), part[band[1]].to_numpy()
            s = score(part[actual].to_numpy(), part[col].to_numpy(),
                      None if weight is None else part[weight].to_numpy(), lo, hi)
            rows.append({**({group: g} if group else {}), "model": model, **s})
    return pd.DataFrame(rows)


def horizon_bucket(h: pd.Series, buckets: list[tuple[int, int]]) -> pd.Series:
    labels = [f"{a:02d}-{b:02d}d" for a, b in buckets]
    edges = [buckets[0][0] - 1] + [b for _, b in buckets]
    return pd.cut(h, bins=edges, labels=labels)
