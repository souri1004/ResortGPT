from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from resortgpt.common.config import load_data_config
from resortgpt.data.generator import generate
from resortgpt.data.generator.calendar import holiday_windows
from resortgpt.data.schemas import TXN_SIGN


def test_config_rejects_bad_date_order():
    with pytest.raises(ValueError):
        load_data_config(overrides={"dates": {"cutoff": "2023-01-01"}})


def test_thanksgiving_is_fourth_thursday():
    tg = next(w for w in holiday_windows(2026) if w["name"] == "Thanksgiving")
    assert tg["days"] == [date(2026, 11, 26)]


def test_same_seed_same_data(cfg):
    a, b = generate(cfg), generate(cfg)
    for name in a.raw:
        pd.testing.assert_frame_equal(a.raw[name], b.raw[name])
    pd.testing.assert_frame_equal(a.fraud_labels, b.fraud_labels)


def test_raw_tables_have_no_hidden_columns(pipeline_run):
    cfg, _ = pipeline_run
    for path in cfg.p.raw.glob("*.csv"):
        cols = pd.read_csv(path, nrows=1).columns
        assert not [c for c in cols if c.startswith("_") or "fraud" in c.lower()], path.name


def test_every_fraud_type_is_injected(pipeline_run):
    cfg, _ = pipeline_run
    fl = pd.read_parquet(cfg.p.labels / "fraud_labels.parquet")
    expected = {"account_takeover", "token_farming_ring", "structuring", "partner_collusion",
                "dormant_reactivation", "booking_point_farming"}
    assert set(fl["fraud_type"]) == expected


def test_fraud_labels_point_at_curated_records(pipeline_run):
    cfg, cur = pipeline_run
    fl = pd.read_parquet(cfg.p.labels / "fraud_labels.parquet")
    txn_ids = set(fl.loc[fl["entity_type"] == "txn", "entity_id"])
    book_ids = set(fl.loc[fl["entity_type"] == "booking", "entity_id"])
    assert txn_ids <= set(cur["token_txn"]["txn_id"])
    assert book_ids <= set(cur["bookings"]["booking_id"])


def test_holdout_covers_90_day_window(pipeline_run):
    cfg, cur = pipeline_run
    h = pd.read_parquet(cfg.p.labels / "holdout_daily_occupancy.parquet")
    assert h["date"].min() == pd.Timestamp("2026-09-01")
    assert h["date"].nunique() == 90
    assert h["resort_id"].nunique() == len(cur["resorts"])


def test_token_balances_never_negative(pipeline_run):
    _, cur = pipeline_run
    t = cur["token_txn"].sort_values(["member_id", "ts", "txn_id"])
    sign = t["type"].map(TXN_SIGN)
    assert sign.notna().all()
    final = (sign * t["amount_rt"]).groupby(t["member_id"]).sum()
    assert (final >= 0).all()


def test_token_bookings_link_to_ledger(pipeline_run):
    """tokens_redeemed on a booking equals the ledger debit carrying that booking_id."""
    _, cur = pipeline_run
    b = cur["bookings"]
    t = cur["token_txn"]
    debits = t[(t["type"] == "redeem") & t["booking_id"].notna()]
    debits = debits.groupby("booking_id")["amount_rt"].sum()
    tok = b[b["tokens_redeemed"] > 0].set_index("booking_id")["tokens_redeemed"]
    assert len(tok) > 0
    pd.testing.assert_series_equal(tok.sort_index(), debits.reindex(tok.index).sort_index(),
                                   check_names=False, check_dtype=False)
    # The ledger is a separate system: debits for bookings lost in the PMS outage or dropped
    # as orphans legitimately have no curated booking.
    linked = debits.index.isin(b.loc[b["payment_type"] == "tokens", "booking_id"])
    assert linked.mean() >= 0.97


def test_owner_stays_at_home_resort(pipeline_run):
    _, cur = pipeline_run
    own = cur["bookings"][cur["bookings"]["payment_type"] == "owner"]
    home = own["member_id"].map(cur["members"].set_index("member_id")["home_resort_id"])
    assert len(own) > 0
    assert (own["resort_id"] == home).all()
    assert (own["checkin"].dt.day_of_week == 5).all()  # Saturday changeover


def test_turned_away_demand_is_mostly_cash(pipeline_run):
    cfg, _ = pipeline_run
    ta = pd.read_parquet(cfg.p.labels / "turned_away_demand.parquet")
    by_pt = ta.groupby("payment_type")["room_nights"].sum()
    assert by_pt.get("owner", 0) == 0  # owner stays are contractual, never refused
    assert by_pt.get("cash", 0) / by_pt.sum() > 0.7
    assert {"history", "holdout"} <= set(ta["period"])


def test_cash_is_worth_more_than_exchange(pipeline_run):
    _, cur = pipeline_run
    b = cur["bookings"]
    per_night = (b["net_revenue"] / b["nights"]).groupby(b["payment_type"]).mean()
    assert per_night["cash"] > per_night["tokens"] > per_night["exchange"] > per_night["owner"]


def test_on_the_books_after_cutoff_exist(pipeline_run):
    """Future stays booked before the cutoff are needed for booking-pace features."""
    cfg, cur = pipeline_run
    b = cur["bookings"]
    cutoff = pd.Timestamp(cfg.dates.cutoff)
    assert (b["booking_date"] <= cutoff).all()
    assert (b["checkin"] > cutoff).sum() > 0


def test_rate_plans_and_cancellation_signals(pipeline_run):
    _, cur = pipeline_run
    b = cur["bookings"]
    nr = b["rate_plan"] == "non_refundable"
    assert (b.loc[nr, "payment_type"] == "cash").all() and nr.any()
    rate = (b["status"] == "cancelled").groupby(nr).mean()
    assert rate[True] < rate[False] / 3


def test_cancelled_bookings_held_inventory(pipeline_run):
    """A booking holds its unit until it cancels, so held units never exceed capacity."""
    _, cur = pipeline_run
    b = cur["bookings"]
    res = cur["resorts"].set_index("resort_id")["room_count"]
    rid = res.index[0]
    night = pd.Timestamp("2025-07-12")
    on = b[(b["resort_id"] == rid) & (b["checkin"] <= night) & (b["checkout"] > night)]
    for day in pd.date_range(night - pd.Timedelta(days=200), night, freq="7D"):
        held = on[(on["booking_date"] <= day) & (on["cancel_date"].isna() | (on["cancel_date"] > day))]
        assert len(held) <= res[rid]
