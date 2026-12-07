"""Time Machine: "what if GRI had used ResortGPT last year?"

Pick a past date T. The data is cut back to exactly what was known at the end of T (bookings
made later vanish, later cancellations are unknown, actuals stop at T); every model is retrained
on that view and produces the same outputs as the live system - 90-day forecast, channel limits,
pricing / promotion actions, cancellation-risk overbooking. Then the 90 days that followed are
replayed to put a dollar figure on each recommendation.

"What actually happened" at sold-out nights comes from our own pace-based unconstrained-demand
estimate on the full history (works on real data); the generator's hidden truth is only shown
as a validation total.

Usage::

    python -m resortgpt.forecast.timemachine            # precompute every configured date
    python -m resortgpt.forecast.timemachine 2025-11-01 # one date
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig, ForecastConfig, load_data_config, load_forecast_config
from resortgpt.common.io import ensure_dir, read_parquet, write_parquet
from resortgpt.common.logging import get_logger
from resortgpt.forecast import allocation as A
from resortgpt.forecast import cancellation as C
from resortgpt.forecast import engine as E
from resortgpt.forecast import unconstrained as U
from resortgpt.forecast.evaluate import score
from resortgpt.forecast.features import Context, build_context

log = get_logger(__name__)
CHANNELS = E.CHANNELS


class World:
    """The full curated history plus 'what happened' arrays, loaded once for many replays."""

    def __init__(self, dcfg: DataConfig, fcfg: ForecastConfig):
        self.dcfg, self.fcfg = dcfg, fcfg
        self.cur = {n: read_parquet(dcfg.p.curated, n)
                    for n in ["resorts", "calendar", "bookings", "daily_occupancy"]}
        self.ctx: Context = build_context(self.cur, dcfg.dates.history_start, dcfg.dates.cutoff,
                                          dcfg.payment_types)
        self.est, _ = U.estimate_turned_away(self.ctx, self.cur["bookings"], fcfg.unconstrained)
        ta = dcfg.p.labels / "turned_away_demand.parquet"
        self.truth = (U.truth_grid(self.ctx, pd.read_parquet(ta), "history") if ta.exists()
                      else None)


def _actuals(w: World, days: np.ndarray) -> pd.DataFrame:
    """Observed results and estimated unconstrained demand per resort-night (long form)."""
    ctx, R = w.ctx, w.ctx.n_resorts
    pts = ctx.payment_types
    out = {"resort_id": np.repeat(ctx.resorts["resort_id"].to_numpy(), len(days)),
           "date": np.tile(ctx.date(days), R),
           "actual_occ": ctx.occ[:, days].ravel(),
           "actual_revpar": ctx.revpar[:, days].ravel()}
    for i, p in enumerate(pts):
        out[f"act_{p}"] = ctx.rooms_p[:, days, i].ravel()
        out[f"act_unc_{p}"] = (ctx.rooms_p[:, days, i] + np.nan_to_num(w.est[:, days, i])).ravel()
    out["lost_demand_pace"] = np.nan_to_num(w.est[:, days]).sum(-1).ravel()
    out["lost_demand_truth"] = (w.truth[:, days].sum(-1).ravel() if w.truth is not None
                                else np.nan)
    df = pd.DataFrame(out)
    d = w.cur["daily_occupancy"][["resort_id", "date", "cash_adr"]]
    d = d.assign(date=pd.to_datetime(d["date"]).astype("datetime64[ns]"))
    return df.merge(d.rename(columns={"cash_adr": "actual_cash_adr"}), on=["resort_id", "date"],
                    how="left")


def replay(w: World, origin: str | pd.Timestamp) -> dict[str, pd.DataFrame | dict]:
    t_start = time.perf_counter()
    dcfg, fcfg, tm = w.dcfg, w.fcfg, w.fcfg.time_machine
    T = pd.Timestamp(origin)
    H = fcfg.horizon_days
    if (T - w.ctx.t0).days + H > w.ctx.cutoff_day:
        raise ValueError(f"{T.date()} + {H} days is past the last observed day")
    pts = dcfg.payment_types
    params = {**fcfg.lightgbm, **tm.lightgbm}

    # 1. The world as it looked on T, and every model retrained on it.
    past = E.as_of(w.cur, T)
    ctx = build_context(past, dcfg.dates.history_start, T, pts)
    est_p, _ = U.estimate_turned_away(ctx, past["bookings"], fcfg.unconstrained)
    ctx.unc_p = ctx.rooms_p + est_p
    train, feats = E.training_frame(ctx, fcfg, step=tm.origin_step_days)
    live, _ = E.forecast_live(ctx, train, feats, fcfg, pts, params)
    live = E.attach_values(live, past["bookings"], T, fcfg, pts)
    live, alloc, actions = E.plan(live, fcfg)

    cc = fcfg.cancellation
    rids = list(ctx.resorts["resort_id"])
    cmodel = C.fit_as_of(past["bookings"], T, pd.Timestamp(cc.train_start), cc, rids)
    flat_rate = float(C.training_rows(past["bookings"], T, pd.Timestamp(cc.train_start), cc,
                                      rids)["label"].mean())
    otb = C.snapshot(past["bookings"], T, H, rids)
    full_status = w.cur["bookings"].set_index("booking_id")["status"]
    otb["label"] = (otb["booking_id"].map(full_status) == "cancelled").astype(int)
    p_cancel = cmodel.predict(otb)
    nights = C.nightly_cancellations(otb, p_cancel, T, H)

    # 2. What actually happened over the next 90 days.
    days = np.arange(ctx.cutoff_day + 1, ctx.cutoff_day + 1 + H)
    act = _actuals(w, days)
    df = (live.merge(alloc.drop(columns=["capacity"]), on=["resort_id", "date"])
          .merge(actions[["resort_id", "date", "action", "change", "gain_usd"]]
                 .rename(columns={"gain_usd": "expected_gain_usd"}), on=["resort_id", "date"])
          .merge(act, on=["resort_id", "date"], how="left")
          .merge(nights, on=["resort_id", "date"], how="left"))
    df[["otb_rooms", "exp_cancel", "var_cancel", "actual_cancel"]] = \
        df[["otb_rooms", "exp_cancel", "var_cancel", "actual_cancel"]].fillna(0)
    ok = df["actual_occ"].notna()                       # outage nights are not scored
    cap = df["capacity"].to_numpy(float)

    # 3a. Channel allocation replayed on actual (unconstrained) demand.
    demand = {p: df[f"act_unc_{p}"].fillna(0).to_numpy(float) for p in CHANNELS}
    values = {p: df[f"value_{p}"].to_numpy(float) for p in CHANNELS}
    owner = df["act_owner"].fillna(0).to_numpy(float)
    sims = {pol: A.simulate(cap, owner, demand, values, df, pol) for pol in ["fcfs", "protect"]}
    df["gain_allocation"] = np.where(ok, sims["protect"]["value"] - sims["fcfs"]["value"], 0)

    # 3b. Pricing / promotion on the cash units left under our allocation.
    e = fcfg.recommendations.price_elasticity
    k = np.clip(cap - owner - sims["protect"]["exchange"] - sims["protect"]["tokens"], 0, None)
    dc, v, ch = demand["cash"], values["cash"], df["change"].to_numpy(float)
    priced = v * (1 + ch) * np.minimum(k, dc * (1 + ch) ** e)
    df["gain_pricing"] = np.where(ok, priced - v * np.minimum(k, dc), 0)
    df["recommended_cash_adr"] = df["actual_cash_adr"] * (1 + ch)

    # 3c. Risk-based overbooking on nights forecast to fill.
    df["full"] = df[["own_p50", "exchange_p50", "tokens_p50", "cash_p50"]].sum(axis=1) >= cap
    df = C.overbooking_plan(df, cc, flat_rate)
    df["final_sold"] = sum(df[f"act_{p}"] for p in pts)
    df["lost_demand"] = df["lost_demand_pace"]
    _, walks, net = C.replay_overbooking(df["overbook_risk_based"], df, cc)
    df["walks"] = np.where(ok, walks, 0)
    df["gain_overbooking"] = np.where(ok, net, 0)
    df["gain_total"] = df["gain_allocation"] + df["gain_pricing"] + df["gain_overbooking"]
    df["origin"] = T

    # 4. Scorecard.
    s = df[ok]
    acc = {m: score(s["actual_occ"], s[f"occ_{m}"], s["capacity"])["wape"]
           for m in ["lightgbm", "pickup", "seasonal_naive"]}
    cov = score(s["actual_occ"], s["occ_p50"], s["capacity"], s["occ_p10"], s["occ_p90"])
    otb_y = otb["label"].to_numpy()
    summary = {
        "origin": T.date().isoformat(),
        "window_end": (T + pd.Timedelta(days=H)).date().isoformat(),
        "wape_lightgbm": acc["lightgbm"], "wape_pickup": acc["pickup"],
        "wape_seasonal_naive": acc["seasonal_naive"],
        "coverage_p10_p90": cov["coverage_p10_p90"],
        "gain_pricing_usd": float(s["gain_pricing"].sum()),
        "gain_allocation_usd": float(s["gain_allocation"].sum()),
        "gain_overbooking_usd": float(s["gain_overbooking"].sum()),
        "gain_total_usd": float(s["gain_total"].sum()),
        "raise_rate_nights": int((s["action"] == "raise_rate").sum()),
        "promote_nights": int((s["action"] == "promote").sum()),
        "overbooked_rooms": float(s["overbook_risk_based"].sum()),
        "walked_guests": float(s["walks"].sum()),
        "cancel_auc": float(C.classification_scores(otb_y, p_cancel, p_cancel)["auc"])
        if 0 < otb_y.sum() < len(otb_y) else np.nan,
        "cancel_expected": float(p_cancel.sum()), "cancel_actual": int(otb_y.sum()),
        "lost_demand_pace": float(s["lost_demand_pace"].sum()),
        "lost_demand_truth": float(s["lost_demand_truth"].sum()),
        "runtime_s": time.perf_counter() - t_start,
    }
    log.info("time machine %s: total $%.0f (pricing %.0f, allocation %.0f, overbooking %.0f) in %.0fs",
             summary["origin"], summary["gain_total_usd"], summary["gain_pricing_usd"],
             summary["gain_allocation_usd"], summary["gain_overbooking_usd"], summary["runtime_s"])
    return {"daily": df, "summary": summary, "opportunities": opportunities(df, ctx.resorts)}


def opportunities(df: pd.DataFrame, resorts: pd.DataFrame, top: int = 25) -> pd.DataFrame:
    """Money left on the table, by resort and week (Saturday changeover)."""
    d = df[df["actual_occ"].notna()].copy()
    d["week"] = d["date"].dt.to_period("W-FRI").dt.start_time
    rr = d["action"] == "raise_rate"
    g = d.assign(adr_now=d["actual_cash_adr"].where(rr), adr_rec=d["recommended_cash_adr"].where(rr),
                 raise_n=rr.astype(int)).groupby(["resort_id", "week"]).agg(
        nights_raise=("raise_n", "sum"), actual_cash_adr=("adr_now", "mean"),
        recommended_cash_adr=("adr_rec", "mean"), occupancy=("actual_occ", "mean"),
        lost_demand=("lost_demand", "sum"), gain_pricing=("gain_pricing", "sum"),
        gain_allocation=("gain_allocation", "sum"), gain_overbooking=("gain_overbooking", "sum"),
        gain_total=("gain_total", "sum"))
    g = g.reset_index().merge(resorts[["resort_id", "name", "region"]], on="resort_id")
    num = g.select_dtypes("number").columns
    g[num] = g[num].round(1)
    return g.sort_values("gain_total", ascending=False).head(top).reset_index(drop=True)


def origins(fcfg: ForecastConfig) -> list[pd.Timestamp]:
    tm = fcfg.time_machine
    return list(pd.date_range(tm.start, tm.end, freq=tm.freq))


def precompute(dcfg: DataConfig, fcfg: ForecastConfig, dates: list | None = None) -> pd.DataFrame:
    out_dir = ensure_dir(fcfg.path(fcfg.paths.forecast) / "time_machine")
    w = World(dcfg, fcfg)
    daily, summ, opp = [], [], []
    for T in dates or origins(fcfg):
        r = replay(w, T)
        keep = ["origin", "resort_id", "date", "h", "capacity", "occ_p10", "occ_p50", "occ_p90",
                "occ_pickup", "occ_seasonal_naive", "actual_occ", "action", "change",
                "actual_cash_adr", "recommended_cash_adr", "protect_cash", "release_tokens",
                "release_exchange", "owner_hold", "overbook_risk_based", "exp_cancel",
                "actual_cancel", "walks", "lost_demand_pace", "lost_demand_truth",
                "gain_pricing", "gain_allocation", "gain_overbooking", "gain_total",
                *[f"act_unc_{p}" for p in CHANNELS], *[f"{p}_p50" for p in CHANNELS]]
        daily.append(r["daily"][keep])
        summ.append(r["summary"])
        opp.append(r["opportunities"].assign(origin=pd.Timestamp(T)))
    new = {"daily": pd.concat(daily, ignore_index=True), "summary": pd.DataFrame(summ),
           "opportunities": pd.concat(opp, ignore_index=True)}
    done = set(pd.to_datetime(new["summary"]["origin"]))
    for name, df in new.items():  # keep earlier replays of other dates
        path = out_dir / f"{name}.parquet"
        if path.exists():
            old = pd.read_parquet(path)
            old = old[~pd.to_datetime(old["origin"]).isin(done)]
            df = pd.concat([old, df], ignore_index=True)
        write_parquet(df.sort_values("origin", kind="stable"), out_dir, name)
    summary = pd.read_parquet(out_dir / "summary.parquet")
    log.info("time machine: %d dates -> %s", len(summary), out_dir)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="ResortGPT Time Machine")
    ap.add_argument("dates", nargs="*", help="origin dates (default: configured monthly range)")
    args = ap.parse_args()
    dcfg, fcfg = load_data_config(), load_forecast_config()
    precompute(dcfg, fcfg, [pd.Timestamp(d) for d in args.dates] or None)


if __name__ == "__main__":
    main()
