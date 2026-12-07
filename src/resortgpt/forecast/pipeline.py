"""D1 pipeline: unconstrained demand -> backtest -> 90-day forecast -> allocation -> actions.

Usage::

    python -m resortgpt.forecast.pipeline                 # full run (+ MLflow)
    python -m resortgpt.forecast.pipeline --no-prophet    # skip the slow Prophet baseline
    python -m resortgpt.forecast.pipeline --no-mlflow

Reads only curated data. The hidden truth in ``data/labels`` (holdout occupancy and
turned-away demand) is used strictly for scoring, never as a model input.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from resortgpt.common.config import (
    DataConfig,
    ForecastConfig,
    load_data_config,
    load_forecast_config,
)
from resortgpt.common.io import ensure_dir, read_parquet, write_json, write_parquet
from resortgpt.common.logging import get_logger
from resortgpt.data.report import Section, write_report
from resortgpt.forecast import allocation as A
from resortgpt.forecast import cancellation as C
from resortgpt.forecast import engine as E
from resortgpt.forecast import models as M
from resortgpt.forecast import plots
from resortgpt.forecast import recommend as REC
from resortgpt.forecast import unconstrained as U
from resortgpt.forecast.evaluate import horizon_bucket, score, score_frame
from resortgpt.forecast.features import Context, build_context, build_frame
from resortgpt.forecast.tracking import Tracker

log = get_logger(__name__)

CHANNELS = ["exchange", "tokens", "cash"]
BASELINES = ["seasonal_naive", "pickup", "prophet"]


@dataclass
class Result:
    metrics: dict[str, float] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    files: list[Path] = field(default_factory=list)


# ------------------------------------------------------------------------------------- helpers
def _load(dcfg: DataConfig) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    cur = {n: read_parquet(dcfg.p.curated, n)
           for n in ["resorts", "calendar", "bookings", "daily_occupancy"]}
    labels = {}
    for n in ["holdout_daily_occupancy", "turned_away_demand"]:
        path = dcfg.p.labels / f"{n}.parquet"
        if path.exists():
            labels[n] = pd.read_parquet(path)
    return cur, labels


def _prophet(ctx: Context, calendar: pd.DataFrame, origin_day: int, H: int) -> pd.DataFrame:
    """Per-resort Prophet occupancy forecast from ``origin_day`` (history up to the origin)."""
    rows = []
    future = ctx.date(origin_day + np.arange(1, H + 1))
    hist_dates = ctx.date(np.arange(origin_day + 1))
    engine = "prophet"
    for i, r in ctx.resorts.iterrows():
        y = ctx.occ[i, :origin_day + 1]
        hist = pd.DataFrame({"ds": hist_dates, "y": y}).dropna()
        yhat, engine = M.prophet_forecast(hist, M.prophet_holidays(calendar, r["region"]), future)
        rows.append(pd.DataFrame({"resort_id": r["resort_id"], "date": future,
                                  "occ_prophet": np.clip(yhat, 0, 1)}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["engine"] = engine
    return out


def _model_table(df: pd.DataFrame, actual_occ: str, actual_rev: str) -> pd.DataFrame:
    """One row per model: occupancy (room-night weighted) and revenue accuracy."""
    rows = []
    for m in ["seasonal_naive", "pickup", "prophet", "lightgbm"]:
        if f"occ_{m}" not in df:
            continue
        lo_hi = (df["occ_p10"], df["occ_p90"]) if m == "lightgbm" else (None, None)
        so = score(df[actual_occ], df[f"occ_{m}"], df["room_count"], *lo_hi)
        row = {"model": m, "occ_wape": so["wape"], "occ_mape": so["mape"], "occ_bias": so["bias"],
               "coverage_p10_p90": so.get("coverage_p10_p90")}
        if f"rev_{m}" in df:
            rl = (df["rev_p10"], df["rev_p90"]) if m == "lightgbm" else (None, None)
            sr = score(df[actual_rev], df[f"rev_{m}"], df["room_count"], *rl)
            row |= {"rev_wape": sr["wape"], "rev_bias": sr["bias"],
                    "rev_coverage_p10_p90": sr.get("coverage_p10_p90")}
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(df: pd.DataFrame, pct: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in pct:
        if c in out:
            out[c] = (out[c].astype(float) * 100).round(1)
    return out


# ------------------------------------------------------------------------------------ the run
def run(dcfg: DataConfig, fcfg: ForecastConfig, prophet: bool | None = None) -> Result:
    t_start = time.perf_counter()
    res = Result()
    H = fcfg.horizon_days
    out_dir = ensure_dir(fcfg.path(fcfg.paths.forecast))
    rep_dir = ensure_dir(fcfg.path(fcfg.paths.reports))
    use_prophet = fcfg.baselines.get("prophet", True) if prophet is None else prophet

    cur, labels = _load(dcfg)
    ctx = build_context(cur, dcfg.dates.history_start, dcfg.dates.cutoff, dcfg.payment_types)
    names = ctx.resorts.set_index("resort_id")["name"]

    # 1. Unconstrained demand on history (pace-based), scored against the hidden truth.
    est, curves = U.estimate_turned_away(ctx, cur["bookings"], fcfg.unconstrained)
    ctx.unc_p = ctx.rooms_p + est
    if "turned_away_demand" in labels:
        truth = U.truth_grid(ctx, labels["turned_away_demand"], "history")
        unc_tab, unc_sum = U.score_estimate(ctx, est, truth)
        res.tables["unconstrained_history"] = unc_tab
        res.metrics |= {f"unc_hist_{k}": v for k, v in unc_sum.items()}
    else:
        truth = None
    log.info("unconstrained demand estimated: %.0f turned-away room-nights", np.nansum(est))

    # 2. Training rows: weekly origins x 40 resorts x 90 horizons.
    train, feats = E.training_frame(ctx, fcfg)
    log.info("training frame: %d rows, %d features", len(train), len(feats))

    # 3. Rolling-origin backtest.
    bt_parts = []
    for f in fcfg.backtest_origins:
        fd = ctx.day(f)
        if fd + H > ctx.cutoff_day:
            log.warning("backtest origin %s has no full 90-day actuals - skipped", f)
            continue
        t0 = time.perf_counter()
        tr = train[train["day"] <= fd]
        te = build_frame(ctx, [fd], H)
        te = te[te["y_occ"].notna()].reset_index(drop=True)
        occ, _ = E.fit_quantiles(tr, te, "y_occ", feats, fcfg, (0, 1))
        rev, _ = E.fit_quantiles(tr, te, "y_revpar", feats, fcfg, (0, None))
        te = E.add_point_forecasts(te, occ, rev)
        if use_prophet:
            te = te.merge(_prophet(ctx, cur["calendar"], fd, H), on=["resort_id", "date"], how="left")
        te["fold"] = str(f)
        bt_parts.append(te)
        log.info("backtest fold %s done in %.1fs", f, time.perf_counter() - t0)
    bt = pd.concat(bt_parts, ignore_index=True)
    bt["bucket"] = horizon_bucket(bt["h"], fcfg.horizon_buckets)
    bt_overall = _model_table(bt, "y_occ", "y_revpar")
    bt_fold = pd.concat([_model_table(g, "y_occ", "y_revpar").assign(fold=k)
                         for k, g in bt.groupby("fold")], ignore_index=True)
    preds = {m: f"occ_{m}" for m in ["seasonal_naive", "pickup", "prophet", "lightgbm"]}
    bt_h = score_frame(bt.assign(rooms=bt["y_occ"]), "y_occ", preds, "room_count",
                       band=("occ_p10", "occ_p90"), group="bucket").rename(columns={"bucket": "bucket"})
    res.tables |= {"backtest_overall": bt_overall, "backtest_by_fold": bt_fold,
                   "backtest_by_horizon": bt_h}
    for r in bt_overall.itertuples(index=False):
        res.metrics |= {f"bt_{r.model}_occ_wape": r.occ_wape, f"bt_{r.model}_occ_bias": r.occ_bias}
        if r.model == "lightgbm":
            res.metrics |= {"bt_lightgbm_coverage": r.coverage_p10_p90,
                            "bt_lightgbm_rev_wape": r.rev_wape}

    # 4. Live forecast from the cutoff, scored against the hidden holdout.
    live, occ_model = E.forecast_live(ctx, train, feats, fcfg, dcfg.payment_types)
    prophet_engine = None
    if use_prophet:
        pr = _prophet(ctx, cur["calendar"], ctx.cutoff_day, H)
        prophet_engine = pr.attrs.get("engine")
        live = live.merge(pr, on=["resort_id", "date"], how="left")

    hold = labels.get("holdout_daily_occupancy")
    if hold is not None:
        hold = hold.assign(date=pd.to_datetime(hold["date"]).astype("datetime64[ns]"))
        h = hold.rename(columns={"occupancy": "actual_occ", "revpar": "actual_revpar"})
        keep = ["resort_id", "date", "actual_occ", "actual_revpar",
                *[f"rooms_{p}" for p in dcfg.payment_types]]
        live = live.merge(h[keep], on=["resort_id", "date"], how="left")
        hold_tab = _model_table(live, "actual_occ", "actual_revpar")
        res.tables["holdout"] = hold_tab
        for r in hold_tab.itertuples(index=False):
            res.metrics |= {f"holdout_{r.model}_occ_wape": r.occ_wape,
                            f"holdout_{r.model}_occ_bias": r.occ_bias}
            if r.model == "lightgbm":
                res.metrics |= {"holdout_lightgbm_coverage": r.coverage_p10_p90,
                                "holdout_lightgbm_rev_wape": r.rev_wape,
                                "holdout_lightgbm_rev_coverage": r.rev_coverage_p10_p90}
        tot = pd.DataFrame([{
            "metric": "occupied room-nights",
            "forecast_p50": (live["occ_p50"] * live["capacity"]).sum(),
            "forecast_p10": (live["occ_p10"] * live["capacity"]).sum(),
            "forecast_p90": (live["occ_p90"] * live["capacity"]).sum(),
            "actual": (live["actual_occ"] * live["capacity"]).sum()}, {
            "metric": "room revenue (USD)",
            "forecast_p50": (live["rev_p50"] * live["capacity"]).sum(),
            "forecast_p10": (live["rev_p10"] * live["capacity"]).sum(),
            "forecast_p90": (live["rev_p90"] * live["capacity"]).sum(),
            "actual": (live["actual_revpar"] * live["capacity"]).sum()}])
        res.tables["holdout_totals"] = tot.round(0)

    # 5. Per-channel unconstrained demand forecasts (fitted in forecast_live) vs the holdout.
    if hold is not None and "turned_away_demand" in labels:
        ta = labels["turned_away_demand"]
        ta = ta[ta["period"] == "holdout"].assign(
            date=lambda x: pd.to_datetime(x["date"]).astype("datetime64[ns]"))
        ta = ta.pivot_table(index=["resort_id", "date"], columns="payment_type",
                            values="room_nights", aggfunc="sum").add_prefix("ta_").reset_index()
        live = live.merge(ta, on=["resort_id", "date"], how="left")
        rows = []
        for p in CHANNELS:
            lost = live[f"ta_{p}"].fillna(0) if f"ta_{p}" in live else 0
            live[f"true_unc_{p}"] = live[f"rooms_{p}"] + lost
            s_unc = score(live[f"true_unc_{p}"], live[f"{p}_p50"], None,
                          live[f"{p}_p10"], live[f"{p}_p90"])
            s_con = score(live[f"true_unc_{p}"], live[f"rooms_{p}"])
            rows.append({"payment_type": p, "true_demand": live[f"true_unc_{p}"].sum(),
                         "forecast_p50": live[f"{p}_p50"].sum(), "wape": s_unc["wape"],
                         "bias": s_unc["bias"], "coverage_p10_p90": s_unc["coverage_p10_p90"],
                         "observed_sales_as_forecast_bias": s_con["bias"]})
        res.tables["channel_demand_holdout"] = pd.DataFrame(rows)
        for r in rows:
            res.metrics[f"holdout_unc_{r['payment_type']}_wape"] = r["wape"]

    # 6. Channel allocation (Littlewood / EMSR-b) and its value on the holdout.
    live = E.attach_values(live, cur["bookings"], dcfg.dates.cutoff, fcfg, dcfg.payment_types)
    live, alloc, actions = E.plan(live, fcfg)
    if hold is not None and "true_unc_cash" in live:
        cap = live["capacity"].to_numpy(float)
        owner = live["rooms_owner"].to_numpy(float)
        demand = {p: live[f"true_unc_{p}"].to_numpy(float) for p in CHANNELS}
        values = {p: live[f"value_{p}"].to_numpy(float) for p in CHANNELS}
        sims = {pol: A.simulate(cap, owner, demand, values, alloc, pol)
                for pol in ["fcfs", "protect", "hindsight"]}
        rows = []
        for pol, s in sims.items():
            rows.append({"policy": pol, **{f"{p}_room_nights": s[p].sum() for p in CHANNELS},
                         "net_value_usd": s["value"].sum()})
        pol_tab = pd.DataFrame(rows).round(0)
        uplift = sims["protect"]["value"].sum() - sims["fcfs"]["value"].sum()
        possible = sims["hindsight"]["value"].sum() - sims["fcfs"]["value"].sum()
        res.tables["allocation_policies"] = pol_tab
        res.metrics |= {"alloc_uplift_usd": uplift, "alloc_possible_usd": possible,
                        "alloc_capture": uplift / possible if possible else np.nan}
        for pol, s in sims.items():
            alloc[f"value_{pol}"] = s["value"]

    # 7. Cancellation risk per booking and risk-based overbooking.
    ob = cancellation_step(dcfg, fcfg, cur, labels, live, res)

    # 8. Recommendations: pricing, promotion, staffing.
    act_sum = REC.summarise_actions(actions, ctx.resorts)
    weekly, staff = REC.staffing(live, fcfg.recommendations)
    by_action = actions.groupby("action").agg(nights=("date", "size"), gain_usd=("gain_usd", "sum"))
    res.tables |= {"actions_top": act_sum, "actions_by_type": by_action.round(0).reset_index()}
    res.metrics |= {"rec_price_gain_usd": float(by_action["gain_usd"].get("raise_rate", 0.0)),
                    "rec_promo_gain_usd": float(by_action["gain_usd"].get("promote", 0.0)),
                    "rec_staffing_saving_usd": staff["usd_saved_vs_flat_roster"]}

    # 9. Explainability: TreeSHAP of the P50 occupancy model on the live forecast.
    contrib = occ_model.contributions(live)
    imp = contrib.drop(columns="bias").abs().mean().sort_values(ascending=False)
    res.tables["shap_top"] = (imp.head(15) * 100).round(2).rename("mean_abs_shap_occ_pts") \
        .reset_index().rename(columns={"index": "feature"})

    # 10. Outputs.
    fc_cols = ["resort_id", "date", "h", "capacity", "occ_p10", "occ_p50", "occ_p90",
               "rev_p10", "rev_p50", "rev_p90",
               *[f"{k}_{q}" for k in ["own", *CHANNELS] for q in ("p10", "p50", "p90")]]
    forecast = live[fc_cols].copy()
    for q in ("p10", "p50", "p90"):
        forecast[f"rooms_{q}"] = forecast[f"occ_{q}"] * forecast["capacity"]
        forecast[f"revenue_{q}"] = forecast[f"rev_{q}"] * forecast["capacity"]
    forecast = forecast.drop(columns=[f"rev_{q}" for q in ("p10", "p50", "p90")])
    unc_hist = _unc_long(ctx, est)
    for name, df in {"forecast_90d": forecast, "backtest_predictions": bt.drop(columns="bucket"),
                     "channel_allocation": alloc, "recommended_actions": actions,
                     "staffing_weekly": weekly, "unconstrained_history": unc_hist,
                     "pace_curves": curves, "overbooking_plan": ob}.items():
        res.files.append(write_parquet(df, out_dir, name))
    model_dir = ensure_dir(out_dir / "models")
    res.files += occ_model.save(model_dir)

    figs = _figures(ctx, live, bt_h, imp, curves, est, truth, names, rep_dir)
    report = _report(dcfg, fcfg, res, live, alloc, staff, prophet_engine, figs, len(train), rep_dir)
    res.files.append(report)
    res.metrics["runtime_s"] = time.perf_counter() - t_start
    write_json(res.metrics, rep_dir / "metrics.json")

    tracker = Tracker(fcfg.mlflow.enabled, fcfg.path(fcfg.mlflow.tracking_dir), fcfg.mlflow.experiment)
    with tracker.run("d1_forecast", tags={"cutoff": str(dcfg.dates.cutoff)}):
        tracker.params({"horizon_days": H, "origin_step_days": fcfg.origin_step_days,
                        "train_rows": len(train), "n_features": len(feats),
                        "backtest_origins": fcfg.backtest_origins, "quantiles": fcfg.quantiles,
                        "prophet_engine": prophet_engine,
                        **{f"lgbm_{k}": v for k, v in fcfg.lightgbm.items()},
                        "close_occupancy": fcfg.unconstrained.close_occupancy})
        tracker.metrics(res.metrics)
        for f in [report, report.with_suffix(".md"), rep_dir / "metrics.json", *figs.values()]:
            tracker.artifact(f, "report")
        for f in model_dir.glob("*.txt"):
            tracker.artifact(f, "models")
        tracker.artifact(out_dir / "forecast_90d.parquet", "forecast")
    log.info("D1 finished in %.1fs -> %s", res.metrics["runtime_s"], report)
    return res


def cancellation_step(dcfg: DataConfig, fcfg: ForecastConfig, cur: dict[str, pd.DataFrame],
                      labels: dict[str, pd.DataFrame], live: pd.DataFrame, res: Result
                      ) -> pd.DataFrame:
    """Out-of-time test of the cancellation model, then the overbooking plan for the next 90 nights.

    Overbooking is a forward recommendation only; it is not replayed on what happened.
    """
    cc = fcfg.cancellation
    b, cutoff = cur["bookings"], pd.Timestamp(dcfg.dates.cutoff)
    rids = list(cur["resorts"].sort_values("resort_id")["resort_id"])
    start = pd.Timestamp(cc.train_start)

    # (a) out-of-time: train as of the first backtest origin, test on later snapshots.
    split = pd.Timestamp(fcfg.backtest_origins[0])
    train_rows = C.training_rows(b, split, start, cc, rids)
    model = C.CancelModel(cc).fit(train_rows)
    flat = C.channel_base_rates(train_rows)
    test = C.training_rows(b, cutoff, split, cc, rids)
    test = test[test["as_of"] >= split]
    p = model.predict(test)
    res.tables["cancel_oot"] = pd.DataFrame([C.classification_scores(
        test["label"].to_numpy(), p, test["channel"].astype(str).map(flat).to_numpy())])
    res.tables["cancel_calibration"] = C.calibration_table(test["label"].to_numpy(), p)
    res.tables["cancel_importance"] = (model.importance().head(10) / model.importance().sum() * 100) \
        .round(1).rename("gain_share_pct").reset_index().rename(columns={"index": "feature"})

    # (b) live: model as of the cutoff scores every booking on the books for the next 90 days.
    model = C.fit_as_of(b, cutoff, start, cc, rids)
    otb = C.snapshot(b, cutoff, fcfg.horizon_days, rids)
    late = labels.get("holdout_cancellations")
    otb["label"] = otb["booking_id"].isin(late["booking_id"]).astype(int) if late is not None else 0
    p = model.predict(otb)
    if late is not None:
        res.tables["cancel_holdout"] = pd.DataFrame([C.classification_scores(
            otb["label"].to_numpy(), p, otb["channel"].astype(str).map(
                C.channel_base_rates(C.training_rows(b, cutoff, start, cc, rids))).to_numpy())])
    nights = C.nightly_cancellations(otb, p, cutoff, fcfg.horizon_days)
    plan = live[["resort_id", "date", "capacity", "value_cash", "own_p50", "exchange_p50",
                 "tokens_p50", "cash_p50"]].merge(nights.drop(columns="actual_cancel"),
                                                  on=["resort_id", "date"], how="left")
    cols = ["otb_rooms", "exp_cancel", "var_cancel"]
    plan[cols] = plan[cols].fillna(0)
    demand = plan[["own_p50", "exchange_p50", "tokens_p50", "cash_p50"]].sum(axis=1)
    plan["full"] = demand >= plan["capacity"]
    plan = C.overbooking_plan(plan, cc)
    ob = plan[plan["overbook_risk_based"] > 0]
    res.tables["overbooking"] = pd.DataFrame([{
        "nights_expected_full": int(plan["full"].sum()), "nights_overbooked": len(ob),
        "rooms_overbooked": float(ob["overbook_risk_based"].sum()),
        "expected_cancellations_on_those_nights": round(float(ob["exp_cancel"].sum()), 1)}])
    res.metrics |= {"overbook_rooms_planned": float(ob["overbook_risk_based"].sum()),
                    "overbook_nights_planned": len(ob)}
    oot = res.tables["cancel_oot"].iloc[0]
    res.metrics |= {"cancel_oot_auc": oot["auc"], "cancel_oot_auc_flat": oot["auc_flat_by_channel"],
                    "cancel_oot_brier": oot["brier"]}
    if "cancel_holdout" in res.tables:
        res.metrics["cancel_holdout_auc"] = float(res.tables["cancel_holdout"]["auc"].iloc[0])
    return plan


def _unc_long(ctx: Context, est: np.ndarray) -> pd.DataFrame:
    R, D, P = est.shape
    idx = np.argwhere(np.nan_to_num(est) > 0.01)
    return pd.DataFrame({
        "resort_id": ctx.resorts["resort_id"].to_numpy()[idx[:, 0]],
        "date": ctx.date(idx[:, 1]),
        "payment_type": np.array(ctx.payment_types)[idx[:, 2]],
        "est_turned_away": est[idx[:, 0], idx[:, 1], idx[:, 2]].round(2),
    })


def _figures(ctx, live, bt_h, imp, curves, est, truth, names, rep_dir) -> dict[str, Path]:
    figs = {}
    # Resorts with the most forecast cash demand above capacity, plus the quietest one.
    pressure = (live.assign(x=live["cash_p50"] + live["tokens_p50"] + live["exchange_p50"]
                            + live["own_p50"] - live["capacity"])
                .groupby("resort_id")["x"].apply(lambda s: s.clip(lower=0).sum()))
    pick = list(pressure.sort_values(ascending=False).index[:3])
    quiet = live.groupby("resort_id")["occ_p50"].mean().idxmin()
    pick = list(dict.fromkeys([*pick, quiet]))
    figs["fan"] = plots.fan_charts(live, [(r, names[r]) for r in pick], rep_dir / "fan_charts.png")
    figs["horizon"] = plots.horizon_wape(bt_h, rep_dir / "backtest_horizon.png")
    figs["shap"] = plots.shap_bar(imp.head(15) * 100, rep_dir / "shap_importance.png")
    region = ctx.resorts.loc[ctx.resorts["resort_id"] == pick[0], "region"].iloc[0]
    figs["pace"] = plots.pace_curves(curves, region, rep_dir / "pace_curves.png")
    if truth is not None:
        i = int(np.nanargmax(np.nansum(est, axis=(1, 2))))
        start = ctx.day(pd.Timestamp(ctx.date(ctx.cutoff_day)) - pd.Timedelta(days=364))
        sl = slice(max(start, 0), ctx.cutoff_day + 1)
        sold = np.nansum(ctx.rooms_p[i, sl], axis=-1)
        d = pd.DataFrame({"date": ctx.date(np.arange(sl.start, sl.stop)), "sold": sold,
                          "unc_est": sold + np.nansum(est[i, sl], axis=-1),
                          "unc_true": sold + truth[i, sl].sum(-1), "capacity": ctx.cap[i]})
        d.loc[np.isnan(ctx.occ[i, sl]), ["sold", "unc_est", "unc_true"]] = np.nan
        rid = ctx.resorts["resort_id"].iloc[i]
        figs["unc"] = plots.unconstrained_vs_sold(
            d, f"{names[rid]}: observed sales vs unconstrained demand (last 12 months)",
            rep_dir / "unconstrained_demand.png")
    return figs


def _report(dcfg, fcfg, res: Result, live, alloc, staff, engine, figs, n_train, rep_dir) -> Path:
    m, t = res.metrics, res.tables
    pct_cols = ["mape", "occ_wape", "occ_mape", "occ_bias", "coverage_p10_p90", "rev_wape", "rev_bias",
                "rev_coverage_p10_p90", "wape", "bias", "observed_sales_as_forecast_bias"]
    secs = [Section(
        "Summary",
        f"Forecast origin (cutoff) {dcfg.dates.cutoff}; horizon {fcfg.horizon_days} days; "
        f"{live['resort_id'].nunique()} resorts. One global LightGBM model per quantile "
        f"(P10/P50/P90) trained on {n_train:,} as-of-origin rows (weekly origins x 1-90 day "
        "horizons). Features use only what was known at the origin: calendar, on-the-books "
        "bookings by channel, last year's actuals and pickup, recent level and price trend.\n\n"
        "Percent columns are in % (WAPE = absolute error / actual, room-night weighted; bias + = "
        "over-forecast; coverage = share of actuals inside P10-P90, target 80%).")]
    if "holdout" in t:
        lg = t["holdout"].set_index("model").loc["lightgbm"]
        secs.append(Section(
            "Live 90-day forecast vs hidden holdout (Sep 1 - Nov 29)",
            f"LightGBM occupancy WAPE {lg['occ_wape']:.1%}, revenue WAPE {lg['rev_wape']:.1%}, "
            f"P10-P90 coverage {lg['coverage_p10_p90']:.0%}.",
            _fmt(t["holdout"], pct_cols).round(1)))
        secs.append(Section("Portfolio totals for the 90 days", table=t["holdout_totals"]))
    secs.append(Section("Forecast vs actual, selected resorts", image=figs["fan"].name))
    secs.append(Section(
        "Rolling-origin backtest (3 folds, all models)",
        f"Folds start {', '.join(map(str, fcfg.backtest_origins))}. Each fold trains only on "
        "nights observed before its origin."
        + (f" Prophet engine: {engine}." if engine else ""),
        _fmt(t["backtest_overall"], pct_cols).round(1)))
    secs.append(Section("Backtest by fold", table=_fmt(t["backtest_by_fold"], pct_cols).round(1)))
    secs.append(Section("Backtest by horizon", image=figs["horizon"].name,
                        table=_fmt(t["backtest_by_horizon"].drop(columns="n"),
                                   pct_cols).round(1)))
    if "unconstrained_history" in t:
        secs.append(Section(
            "Hidden demand: pace-based estimate vs hidden truth (history)",
            "Sold-out nights hide the guests who were turned away. The estimate uses only booking "
            "pace (see the module docstring); the truth file is used only for this score. "
            f"Estimated {m['unc_hist_estimated_total']:,.0f} vs true "
            f"{m['unc_hist_true_total']:,.0f} turned-away room-nights "
            f"(ratio {m['unc_hist_ratio_est_to_true']:.2f}); resort-night WAPE "
            f"{m['unc_hist_wape_resort_night']:.0%} (assuming zero lost demand = 100%); "
            f"correlation {m['unc_hist_corr_resort_night']:.2f}. The holdout scores below "
            "are out-of-sample.",
            t["unconstrained_history"]))
        secs.append(Section("Booking pace by channel", image=figs["pace"].name))
        if "unc" in figs:
            secs.append(Section("Observed sales vs unconstrained demand", image=figs["unc"].name))
    if "channel_demand_holdout" in t:
        secs.append(Section(
            "Per-channel unconstrained demand forecast vs holdout truth",
            "Truth = holdout rooms sold + hidden turned-away demand. "
            "'observed_sales_as_forecast_bias' shows how far a model trained on sales alone would "
            "under-call demand.",
            _fmt(t["channel_demand_holdout"], pct_cols).round(1)))
    if "allocation_policies" in t:
        secs.append(Section(
            "Channel allocation: value on the holdout window",
            "Booking limits per resort-night from Littlewood's rule (protect units for cash while "
            "P(cash demand > protected) > v_tokens / v_cash; EMSR-b for the nested exchange "
            "limit). Each policy is replayed on the true unconstrained demand; exchange and "
            "token guests book first, cash last. 'hindsight' is the perfect-information upper "
            f"bound. Uplift vs first-come-first-served: ${m['alloc_uplift_usd']:,.0f} net "
            f"({m['alloc_capture']:.0%} of the ${m['alloc_possible_usd']:,.0f} available).",
            t["allocation_policies"]))
        top = (alloc.assign(gain=alloc["value_protect"] - alloc["value_fcfs"])
               .sort_values("gain", ascending=False).head(10))
        top = top.merge(live[["resort_id", "date"]].drop_duplicates(), on=["resort_id", "date"])
        secs.append(Section("Allocation decisions on the highest-value nights", table=top[[
            "resort_id", "date", "capacity", "owner_hold", "protect_cash", "release_tokens",
            "release_exchange", "demand_cash_p50", "demand_tokens_p50", "demand_exchange_p50",
            "gain"]].assign(date=lambda x: x["date"].dt.date).round(0)))
    if "cancel_oot" in t:
        oot = t["cancel_oot"].iloc[0]
        secs.append(Section(
            "Booking-level cancellation risk",
            "Every booking on the books gets its own probability of cancelling before check-in "
            "(LightGBM on snapshots of the books; features: lead time, days held, days to "
            "check-in, channel, rate plan, price vs resort norm, stay shape, the member's own "
            f"cancellation history). Out-of-time test (trained to {fcfg.backtest_origins[0]}, "
            f"tested on later snapshots): AUC {oot['auc']:.3f} vs {oot['auc_flat_by_channel']:.3f} "
            "for a flat per-channel rate.",
            t["cancel_oot"].round(4)))
        if "cancel_holdout" in t:
            secs.append(Section("Cancellation risk on the books at the cutoff, scored on the holdout",
                                table=t["cancel_holdout"].round(4)))
        secs.append(Section("Calibration (out-of-time, by risk decile)", table=t["cancel_calibration"]))
        secs.append(Section("What drives cancellation risk (gain share, %)",
                            table=t["cancel_importance"]))
    if "overbooking" in t:
        cc = fcfg.cancellation
        secs.append(Section(
            "Overbooking plan for the next 90 nights",
            "A forward recommendation only (not replayed on past dates). Only nights the forecast "
            "expects to fill are overbooked. Buffer = floor(E[cancelled room-nights] - z x sd) from "
            "each booking's cancellation probability, so the chance of walking a guest stays under "
            f"{cc.walk_risk:.0%}; capped at {cc.max_overbook_share:.0%} of units.",
            t["overbooking"]))
    secs.append(Section(
        "Recommended actions (pricing and promotion)",
        f"Price response uses elasticity {fcfg.recommendations.price_elasticity} (assumption). "
        f"Rate rises on {fcfg.recommendations.price_up_occupancy:.0%}+ nights are worth "
        f"${m['rec_price_gain_usd']:,.0f}; promotions on nights under "
        f"{fcfg.recommendations.promo_occupancy:.0%} are worth ${m['rec_promo_gain_usd']:,.0f}.",
        t["actions_top"]))
    secs.append(Section(
        "Staffing (housekeeping)",
        f"Daily housekeepers = ceil(P90 occupied units / {fcfg.recommendations.rooms_per_housekeeper})."
        f" Versus a flat roster sized for each resort's busiest day: "
        f"{staff['shifts_saved_vs_flat_roster']:,.0f} shifts saved = "
        f"${staff['usd_saved_vs_flat_roster']:,.0f} at ${fcfg.recommendations.housekeeper_shift_cost:.0f}"
        " per shift. The weekly roster is in data/forecast/staffing_weekly.parquet."))
    secs.append(Section("Explainability (TreeSHAP, P50 occupancy model)", image=figs["shap"].name,
                        table=t["shap_top"]))
    return write_report(secs, rep_dir, name="d1_forecast", title="ResortGPT - D1 Demand Forecast")


def main() -> None:
    ap = argparse.ArgumentParser(description="ResortGPT D1 forecast")
    ap.add_argument("--data-config", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-prophet", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--demo", action="store_true",
                    help="Fast 90-day forecast and two historical replays, without Prophet or MLflow.")
    args = ap.parse_args()
    dcfg = load_data_config(args.data_config) if args.data_config else load_data_config()
    over = {"mlflow": {"enabled": False}} if args.no_mlflow else None
    fcfg = (load_forecast_config(args.config, over) if args.config
            else load_forecast_config(overrides=over))
    if args.demo:
        from resortgpt.forecast.timemachine import precompute

        fcfg.origin_step_days = 28
        fcfg.lightgbm.update(n_estimators=55, n_jobs=3)
        fcfg.cancellation.snapshot_step_days = 60
        fcfg.cancellation.lightgbm.update(n_estimators=50, n_jobs=3)
        fcfg.time_machine.origin_step_days = 35
        fcfg.time_machine.lightgbm.update(n_estimators=35, n_jobs=3)
        fcfg.mlflow.enabled = False
        run(dcfg, fcfg, prophet=False)
        precompute(dcfg, fcfg, [pd.Timestamp(d) for d in fcfg.backtest_origins[-2:]])
    else:
        run(dcfg, fcfg, prophet=False if args.no_prophet else None)


if __name__ == "__main__":
    main()
