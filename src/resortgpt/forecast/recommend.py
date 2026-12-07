"""Turn the 90-day forecast into actions with a dollar value.

* Pricing   - nights forecast at >= ``price_up_occupancy`` (or with cash demand above the units
              left for cash): test rate increases on the cash channel and keep the best one.
* Promotion - nights forecast below ``promo_occupancy``: a cash discount, kept only if the extra
              volume more than pays for the lower rate. Token/exchange inventory is released on
              these nights by the allocation step at no cost.
* Staffing  - housekeepers needed per day from the P90 occupied-units forecast, compared with a
              flat roster sized for the busiest day of the window.

Price response uses a constant elasticity (configurable assumption): demand x (1 + change)^e.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.common.config import Recommendations


def _cash_revenue(v: np.ndarray, room_left: np.ndarray, demand: np.ndarray, change: float,
                  e: float) -> np.ndarray:
    return v * (1 + change) * np.minimum(room_left, demand * (1 + change) ** e)


def nightly_actions(fc: pd.DataFrame, rcfg: Recommendations) -> pd.DataFrame:
    """``fc`` per resort-night: occ_p50, cash_p50 (unconstrained), cash_room (units left for
    cash after token/exchange bookings), value_cash."""
    v, room, dem = (fc[c].to_numpy(float) for c in ["value_cash", "cash_room", "cash_p50"])
    e = rcfg.price_elasticity
    base = _cash_revenue(v, room, dem, 0.0, e)
    out = fc[["resort_id", "date", "occ_p50"]].copy()
    out["action"] = "hold"
    out["change"] = 0.0
    out["gain_usd"] = 0.0

    hot = (fc["occ_p50"].to_numpy() >= rcfg.price_up_occupancy) | (dem > room)
    grid = np.array(rcfg.price_grid)
    revs = np.stack([_cash_revenue(v, room, dem, c, e) for c in grid], axis=1)
    best = revs.argmax(axis=1)
    gain = revs[np.arange(len(fc)), best] - base
    m = hot & (grid[best] > 0) & (gain > 0)
    out.loc[m, "action"] = "raise_rate"
    out.loc[m, "change"] = grid[best][m]
    out.loc[m, "gain_usd"] = gain[m]

    cold = fc["occ_p50"].to_numpy() < rcfg.promo_occupancy
    promo_gain = _cash_revenue(v, room, dem, -rcfg.promo_discount, e) - base
    m = cold & (promo_gain > 0)
    out.loc[m, "action"] = "promote"
    out.loc[m, "change"] = -rcfg.promo_discount
    out.loc[m, "gain_usd"] = promo_gain[m]
    return out


def summarise_actions(actions: pd.DataFrame, resorts: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Group consecutive nights with the same action into date ranges, ranked by $ gain."""
    a = actions[actions["action"] != "hold"].sort_values(["resort_id", "action", "date"])
    if a.empty:
        return pd.DataFrame(columns=["resort", "action", "from", "to", "nights", "change", "gain_usd"])
    new_run = ((a["resort_id"] != a["resort_id"].shift()) | (a["action"] != a["action"].shift())
               | (a["date"].diff().dt.days != 1))
    a = a.assign(run=new_run.cumsum())
    g = a.groupby("run").agg(resort_id=("resort_id", "first"), action=("action", "first"),
                             start=("date", "min"), end=("date", "max"), nights=("date", "size"),
                             change=("change", "mean"), gain_usd=("gain_usd", "sum"))
    g = g.merge(resorts[["resort_id", "name"]], on="resort_id")
    g["change"] = (g["change"] * 100).round(0).astype(int).astype(str) + "%"
    g["from"], g["to"] = g["start"].dt.date, g["end"].dt.date
    g["gain_usd"] = g["gain_usd"].round(0).astype(int)
    return (g.sort_values("gain_usd", ascending=False)
            [["name", "action", "from", "to", "nights", "change", "gain_usd"]]
            .rename(columns={"name": "resort"}).head(top).reset_index(drop=True))


def staffing(fc: pd.DataFrame, rcfg: Recommendations) -> tuple[pd.DataFrame, dict[str, float]]:
    """Weekly housekeeping roster per resort from the P90 occupied-units forecast."""
    need = np.ceil(fc["occ_p90"] * fc["capacity"] / rcfg.rooms_per_housekeeper)
    f = fc[["resort_id", "date"]].assign(housekeepers=need)
    flat = f.groupby("resort_id")["housekeepers"].transform("max")
    saved_shifts = float((flat - f["housekeepers"]).sum())
    weekly = (f.assign(week=f["date"].dt.to_period("W-SAT").dt.start_time)
              .groupby(["resort_id", "week"])["housekeepers"].agg(["mean", "max"]).round(1)
              .reset_index().rename(columns={"mean": "avg_per_day", "max": "peak_day"}))
    summary = {"shifts_saved_vs_flat_roster": saved_shifts,
               "usd_saved_vs_flat_roster": saved_shifts * rcfg.housekeeper_shift_cost,
               "total_shifts_planned": float(f["housekeepers"].sum())}
    return weekly, summary
