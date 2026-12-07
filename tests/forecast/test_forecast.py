from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from resortgpt.common.config import load_forecast_config
from resortgpt.forecast import allocation as A
from resortgpt.forecast import cancellation as C
from resortgpt.forecast import engine as E
from resortgpt.forecast import unconstrained as U
from resortgpt.forecast.evaluate import score
from resortgpt.forecast.features import build_context, build_frame, feature_columns


@pytest.fixture(scope="module")
def ctx(pipeline_run):
    cfg, cur = pipeline_run
    return build_context(cur, cfg.dates.history_start, cfg.dates.cutoff, cfg.payment_types)


@pytest.fixture(scope="module")
def forecast_run(pipeline_run, tmp_path_factory):
    from resortgpt.forecast.pipeline import run

    cfg, _ = pipeline_run
    out = tmp_path_factory.mktemp("d1")
    fcfg = load_forecast_config(overrides={
        "lightgbm": {"n_estimators": 40}, "mlflow": {"enabled": False},
        "paths": {"forecast": str(out / "forecast"), "reports": str(out / "reports")}})
    return fcfg, run(cfg, fcfg, prophet=False)


def test_on_the_books_matches_bookings(pipeline_run, ctx):
    _, cur = pipeline_run
    b = cur["bookings"]
    origin = pd.Timestamp("2025-06-30")
    night = pd.Timestamp("2025-08-15")
    held = b[(b["booking_date"] <= origin) & (b["checkin"] <= night) & (b["checkout"] > night)
             & (b["cancel_date"].isna() | (b["cancel_date"] > origin))]
    rooms, _ = ctx.nights.otb(ctx.day(origin), ctx.day(night), 1, ctx.n_resorts,
                              len(ctx.payment_types))
    expected = held.groupby("resort_id").size().reindex(ctx.resorts["resort_id"], fill_value=0)
    assert rooms[:, 0, :].sum(-1).tolist() == expected.tolist()


def test_features_use_only_information_known_at_origin(pipeline_run, ctx):
    """Rebuild the data as it looked on the origin date: features must not change."""
    cfg, cur = pipeline_run
    origin = pd.Timestamp("2025-10-31")
    past = E.as_of(cur, origin)
    ctx_past = build_context(past, cfg.dates.history_start, cfg.dates.cutoff, cfg.payment_types)

    full = build_frame(ctx, [ctx.day(origin)], 90)
    then = build_frame(ctx_past, [ctx.day(origin)], 90)
    cols = feature_columns(full, extra_unc=False)
    pd.testing.assert_frame_equal(full[cols], then[cols])


def test_score_metrics():
    s = score(np.array([10.0, 20.0]), np.array([12.0, 18.0]), lo=np.array([9, 19]),
              hi=np.array([11, 21]))
    assert s["wape"] == pytest.approx(4 / 30)
    assert s["bias"] == pytest.approx(0.0)
    assert s["coverage_p10_p90"] == 1.0


def _fc(cash_value: float) -> pd.DataFrame:
    return pd.DataFrame({
        "resort_id": ["R1"], "date": [pd.Timestamp("2026-11-26")], "capacity": [100],
        "own_p50": [10.0],
        "exchange_p10": [10.0], "exchange_p50": [15.0], "exchange_p90": [20.0],
        "tokens_p10": [20.0], "tokens_p50": [25.0], "tokens_p90": [30.0],
        "cash_p10": [50.0], "cash_p50": [60.0], "cash_p90": [70.0],
        "value_exchange": [30.0], "value_tokens": [300.0], "value_cash": [cash_value]})


def test_littlewood_protects_cash_only_when_it_pays():
    rich = A.protection_levels(_fc(600.0)).iloc[0]
    flat = A.protection_levels(_fc(300.0)).iloc[0]
    assert rich["owner_hold"] == 10
    assert 55 <= rich["protect_cash"] <= 70           # about the cash demand
    assert rich["release_exchange"] <= rich["release_tokens"] <= 90
    assert flat["protect_cash"] < rich["protect_cash"]


def test_hindsight_is_an_upper_bound():
    rng = np.random.default_rng(0)
    n = 200
    cap = np.full(n, 50.0)
    owner = rng.integers(0, 10, n).astype(float)
    demand = {p: rng.uniform(0, 40, n) for p in ["exchange", "tokens", "cash"]}
    values = {"exchange": np.full(n, 30.0), "tokens": np.full(n, 250.0), "cash": np.full(n, 400.0)}
    fc = pd.DataFrame({"release_exchange": np.full(n, 10.0), "release_tokens": np.full(n, 25.0)})
    v = {p: A.simulate(cap, owner, demand, values, fc, p)["value"].sum()
         for p in ["fcfs", "protect", "hindsight"]}
    assert v["hindsight"] >= max(v["fcfs"], v["protect"])


def test_unconstrained_estimate_tracks_hidden_truth(pipeline_run, ctx):
    cfg, cur = pipeline_run
    fcfg = load_forecast_config()
    est, _ = U.estimate_turned_away(ctx, cur["bookings"], fcfg.unconstrained)
    truth = U.truth_grid(ctx, pd.read_parquet(cfg.p.labels / "turned_away_demand.parquet"))
    _, s = U.score_estimate(ctx, est, truth)
    assert 0.7 < s["ratio_est_to_true"] < 1.3
    assert s["corr_resort_night"] > 0.7
    assert np.nansum(est[..., ctx.payment_types.index("owner")]) == 0


def test_d1_pipeline_end_to_end(forecast_run):
    fcfg, res = forecast_run
    fc = pd.read_parquet(fcfg.path(fcfg.paths.forecast) / "forecast_90d.parquet")
    assert fc["h"].between(1, 90).all() and fc["date"].nunique() == 90
    assert (fc["occ_p10"] <= fc["occ_p50"]).all() and (fc["occ_p50"] <= fc["occ_p90"]).all()
    assert fc[["occ_p10", "occ_p90"]].stack().between(0, 1).all()

    bt = res.tables["backtest_overall"].set_index("model")
    assert bt.loc["lightgbm", "occ_wape"] < bt.loc["seasonal_naive", "occ_wape"]
    assert 0.6 < res.metrics["holdout_lightgbm_coverage"] < 0.95

    pol = res.tables["allocation_policies"].set_index("policy")["net_value_usd"]
    assert pol["hindsight"] >= pol["protect"] >= pol["fcfs"] * 0.99

    alloc = pd.read_parquet(fcfg.path(fcfg.paths.forecast) / "channel_allocation.parquet")
    assert (alloc["release_exchange"] <= alloc["release_tokens"]).all()
    assert (alloc["protect_cash"] + alloc["release_tokens"] + alloc["owner_hold"]
            <= alloc["capacity"] + 1).all()

    report = fcfg.path(fcfg.paths.reports) / "d1_forecast.md"
    assert "Rolling-origin backtest" in report.read_text(encoding="utf-8")


def test_cancellation_model_beats_flat_rate_out_of_time(pipeline_run):
    cfg, cur = pipeline_run
    fcfg = load_forecast_config()
    cc = fcfg.cancellation
    b = cur["bookings"]
    rids = sorted(cur["resorts"]["resort_id"])
    split, start = pd.Timestamp("2025-08-31"), pd.Timestamp(cc.train_start)
    train = C.training_rows(b, split, start, cc, rids)
    assert train["checkin"].max() <= split          # only outcomes known at the split
    model = C.CancelModel(cc).fit(train)
    test = C.training_rows(b, pd.Timestamp(cfg.dates.cutoff), split, cc, rids)
    test = test[test["as_of"] >= split]
    flat = test["channel"].astype(str).map(C.channel_base_rates(train)).to_numpy()
    s = C.classification_scores(test["label"].to_numpy(), model.predict(test), flat)
    assert s["auc"] > s["auc_flat_by_channel"] + 0.05
    assert abs(s["predicted_cancel_rate"] - s["actual_cancel_rate"]) < 0.02


def test_overbooking_plan_is_forward_only_and_safe():
    """Buffer only on nights forecast to fill, below expected cancellations, capped at 10%."""
    cc = load_forecast_config().cancellation
    nights = pd.DataFrame({"capacity": [100, 100, 100, 50], "exp_cancel": [12.0, 12.0, 1.0, 30.0],
                           "var_cancel": [9.0, 9.0, 0.9, 20.0], "full": [True, False, True, True]})
    plan = C.overbooking_plan(nights, cc)
    b = plan["overbook_risk_based"].tolist()
    assert b[0] == 7            # floor(12 - 1.645 * 3)
    assert b[1] == 0            # not expected to fill: no overbooking
    assert b[2] == 0            # too few expected cancellations to be safe
    assert b[3] == 5            # capped at 10% of 50 units
    assert not hasattr(C, "replay_overbooking")     # never replayed on past outcomes


def test_time_machine_replay(pipeline_run, tmp_path):
    from resortgpt.forecast import timemachine as TM

    cfg, _ = pipeline_run
    fcfg = load_forecast_config(overrides={
        "time_machine": {"lightgbm": {"n_estimators": 30}},
        "paths": {"forecast": str(tmp_path / "forecast"), "reports": str(tmp_path / "r")}})
    r = TM.replay(TM.World(cfg, fcfg), "2025-11-01")
    d, s = r["daily"], r["summary"]
    assert d["date"].min() == pd.Timestamp("2025-11-02") and d["date"].nunique() == 90
    assert s["wape_lightgbm"] < s["wape_seasonal_naive"]
    assert abs(s["gain_total_usd"] - (s["gain_pricing_usd"] + s["gain_allocation_usd"])) < 1
    assert not any("overbook" in k or "walk" in k for k in [*s, *d.columns])
    assert not r["opportunities"].empty
