"""Synthetic data generator - orchestrates every table and writes raw data + hidden labels.

Outputs
-------
data/raw/*.csv                              dirty extracts, as a source system would deliver
data/labels/fraud_labels.parquet            hidden fraud ground truth (entity, type)
data/labels/dq_manifest.parquet             every injected data-quality issue
data/labels/holdout_daily_occupancy.parquet true occupancy for the 90-day forecast window
data/labels/member_personas.parquet         hidden behaviour persona (for D3 segment checks)
data/labels/turned_away_demand.parquet      room-nights refused at full resorts, per payment type
                                            (true unconstrained-demand gap; never a model input)
data/labels/holdout_cancellations.parquet   bookings on the books at the cutoff that cancel later
                                            (scores the cancellation / overbooking model)
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from resortgpt.common.config import DataConfig
from resortgpt.common.io import write_csv, write_json, write_parquet
from resortgpt.common.logging import get_logger
from resortgpt.data.generator.activity import make_exchanges, make_loyalty_events
from resortgpt.data.generator.bookings import assign_booking_ids, make_bookings
from resortgpt.data.generator.calendar import make_calendar
from resortgpt.data.generator.fraud import (
    make_farming_rings,
    make_point_farming_bookings,
    plan_token_scenarios,
    register_farming_earns,
)
from resortgpt.data.generator.inject_dq import inject_bookings, inject_members, inject_token_txn
from resortgpt.data.generator.members import make_members
from resortgpt.data.generator.resorts import make_resorts, public_columns
from resortgpt.data.generator.tokens import simulate_tokens
from resortgpt.data.occupancy import add_net_revenue, daily_occupancy, room_nights

log = get_logger(__name__)

STREAMS = ["resorts", "calendar", "members", "bookings", "fraud", "tokens", "activity",
           "dq", "ids"]


@dataclass
class GeneratedData:
    raw: dict[str, pd.DataFrame]
    fraud_labels: pd.DataFrame
    dq_manifest: pd.DataFrame
    holdout: pd.DataFrame
    personas: pd.DataFrame
    turned_away: pd.DataFrame
    late_cancellations: pd.DataFrame


def _rngs(seed: int) -> dict[str, np.random.Generator]:
    """Independent random stream per component, so changing one table doesn't shift others."""
    return {name: np.random.default_rng([seed, i]) for i, name in enumerate(STREAMS)}


def generate(cfg: DataConfig) -> GeneratedData:
    """Build every table in memory (no I/O)."""
    t0 = time.perf_counter()
    r = _rngs(cfg.seed)
    cutoff = pd.Timestamp(cfg.dates.cutoff)

    resorts = make_resorts(cfg, r["resorts"])
    calendar, uplift = make_calendar(cfg, r["calendar"])
    members = make_members(cfg, resorts, r["members"])
    log.info("resorts=%d members=%d calendar_rows=%d", len(resorts), len(members), len(calendar))

    truth, refused = make_bookings(cfg, resorts, uplift, members, r["bookings"])
    truth["_fraud_type"] = None
    plan = plan_token_scenarios(cfg, members, r["fraud"])
    farm = make_point_farming_bookings(cfg, plan, resorts, r["fraud"])
    truth = assign_booking_ids(pd.concat([truth, farm], ignore_index=True), r["ids"])
    register_farming_earns(cfg, plan, truth)
    log.info("truth bookings=%d, turned-away requests=%d (%.1fs)", len(truth), len(refused),
             time.perf_counter() - t0)

    # 90-day holdout truth (what actually happened after the cutoff)
    holdout = daily_occupancy(add_net_revenue(truth, cfg), public_columns(resorts),
                              cutoff + pd.Timedelta(days=1), pd.Timestamp(cfg.dates.holdout_end),
                              cfg.payment_types)
    # Hidden truth: room-nights refused because the resort was full (unconstrained demand gap)
    turned_away = room_nights(refused, pd.Timestamp(cfg.dates.history_start),
                              pd.Timestamp(cfg.dates.holdout_end), ["resort_id", "payment_type"])
    turned_away["period"] = (turned_away["date"] > cutoff).map({True: "holdout", False: "history"})

    # Snapshot "as of cutoff": future bookings are on the books, future cancellations unknown.
    snap = truth[truth["booking_date"] <= cutoff].copy()
    late_cancel = snap["cancel_date"] > cutoff
    late_cancellations = snap.loc[late_cancel, ["booking_id", "cancel_date"]].reset_index(drop=True)
    snap.loc[late_cancel, "status"] = "confirmed"
    snap.loc[late_cancel, "cancel_date"] = pd.NaT

    ledger, charged = simulate_tokens(cfg, members, resorts, snap, plan, r["tokens"])
    snap["tokens_redeemed"] = snap["booking_id"].map(charged).fillna(0).astype(int)
    ring_members, ring_txn = make_farming_rings(cfg, members, r["fraud"])
    ledger = pd.concat([ledger, ring_txn], ignore_index=True)
    ledger = ledger[ledger["ts"] <= cutoff + pd.Timedelta(days=1)]
    ledger = ledger.sort_values(["ts", "member_id"], kind="stable").reset_index(drop=True)
    ledger.insert(0, "txn_id", [f"T{i:09d}" for i in range(1, len(ledger) + 1)])
    ledger["usd_value"] = (ledger["amount_rt"] * cfg.tokens.usd_per_token).round(2)
    log.info("token txns=%d (%.1fs)", len(ledger), time.perf_counter() - t0)

    all_members = pd.concat([members, ring_members], ignore_index=True)
    exchanges = make_exchanges(cfg, members, resorts, r["activity"])
    loyalty = make_loyalty_events(cfg, all_members, r["activity"])

    # --- labels ---------------------------------------------------------------------------
    fl = [
        snap.loc[snap["_fraud_type"].notna(), ["booking_id", "_fraud_type"]]
        .rename(columns={"booking_id": "entity_id"}).assign(entity_type="booking"),
        ledger.loc[ledger["_fraud_type"].notna(), ["txn_id", "_fraud_type"]]
        .rename(columns={"txn_id": "entity_id"}).assign(entity_type="txn"),
        ledger.loc[ledger["_fraud_type"].notna(), ["member_id", "_fraud_type"]]
        .drop_duplicates().rename(columns={"member_id": "entity_id"})
        .assign(entity_type="member"),
    ]
    fraud_labels = (pd.concat(fl, ignore_index=True)
                    .rename(columns={"_fraud_type": "fraud_type"})
                    [["entity_type", "entity_id", "fraud_type"]])
    personas = all_members[["member_id", "_persona"]].rename(columns={"_persona": "persona"})

    # --- inject data-quality issues ------------------------------------------------------
    outage_resort = str(r["dq"].choice(resorts["resort_id"].to_numpy()))
    raw_bookings, m1 = inject_bookings(snap, cfg, r["dq"], outage_resort)
    raw_txn, m2 = inject_token_txn(ledger, cfg, r["dq"])
    member_cols = [c for c in all_members.columns if not c.startswith("_")]
    raw_members, m3 = inject_members(all_members[member_cols], cfg, r["dq"])
    manifest = pd.DataFrame(m1 + m2 + m3)

    cal_out = calendar.copy()
    cal_out["date"] = cal_out["date"].dt.strftime("%Y-%m-%d")
    for df, cols in [(exchanges, ["request_date", "travel_week_start"]), (loyalty, ["ts"])]:
        for c in cols:
            df[c] = df[c].dt.strftime("%Y-%m-%d")

    raw = {
        "resorts": public_columns(resorts),
        "calendar": cal_out,
        "members": raw_members,
        "bookings": raw_bookings,
        "token_txn": raw_txn,
        "exchanges": exchanges,
        "loyalty_events": loyalty,
    }
    log.info("generation finished in %.1fs", time.perf_counter() - t0)
    return GeneratedData(raw=raw, fraud_labels=fraud_labels, dq_manifest=manifest,
                         holdout=holdout, personas=personas, turned_away=turned_away,
                         late_cancellations=late_cancellations)


def generate_and_write(cfg: DataConfig) -> GeneratedData:
    """Generate everything and persist raw CSVs + hidden labels."""
    data = generate(cfg)
    p = cfg.p
    for name, df in data.raw.items():
        write_csv(df, p.raw, name)
    write_parquet(data.fraud_labels, p.labels, "fraud_labels")
    write_parquet(data.dq_manifest, p.labels, "dq_manifest")
    write_parquet(data.holdout, p.labels, "holdout_daily_occupancy")
    write_parquet(data.personas, p.labels, "member_personas")
    write_parquet(data.turned_away, p.labels, "turned_away_demand")
    write_parquet(data.late_cancellations, p.labels, "holdout_cancellations")
    summary = {
        "seed": cfg.seed,
        "rows": {k: len(v) for k, v in data.raw.items()},
        "fraud_labels": data.fraud_labels.groupby(["entity_type", "fraud_type"]).size()
        .reset_index(name="n").to_dict("records"),
        "dq_injected": data.dq_manifest.groupby(["table", "issue"]).size()
        .reset_index(name="n").to_dict("records"),
    }
    write_json(summary, p.labels / "generation_summary.json")
    log.info("raw data written to %s", p.raw)
    return data
