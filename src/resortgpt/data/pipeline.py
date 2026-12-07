"""Data pipeline: generate -> validate (before) -> clean -> curate -> validate (after) -> report.

Usage::

    python -m resortgpt.data.pipeline            # generate + clean (default: all)
    python -m resortgpt.data.pipeline generate   # raw data + labels only
    python -m resortgpt.data.pipeline clean      # clean existing raw data

If real data is supplied later, drop the CSVs into ``data/raw`` and run ``clean`` only.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import pandas as pd

from resortgpt.common.config import DataConfig, load_data_config
from resortgpt.common.io import read_csv_raw, write_parquet
from resortgpt.common.logging import get_logger
from resortgpt.data import quality as q
from resortgpt.data.occupancy import add_net_revenue, daily_occupancy
from resortgpt.data.report import Section, reconcile, write_report
from resortgpt.data.schemas import SCHEMAS, count_violations

log = get_logger(__name__)

TABLES = ["resorts", "calendar", "members", "bookings", "token_txn", "exchanges",
          "loyalty_events"]


def load_raw(cfg: DataConfig) -> dict[str, pd.DataFrame]:
    return {t: read_csv_raw(cfg.p.raw, t) for t in TABLES}


def clean_all(cfg: DataConfig, raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame],
                                                                       list[q.Step]]:
    """Run every cleaner and derive daily occupancy. Pure: no file I/O."""
    resorts = q.clean_resorts(raw["resorts"])
    members, s_mem = q.clean_members(raw["members"])
    bookings, s_book = q.clean_bookings(raw["bookings"], resorts)
    bookings = add_net_revenue(bookings, cfg)  # derived from channel economics in config
    txn, s_txn = q.clean_token_txn(raw["token_txn"])
    daily = daily_occupancy(bookings, resorts, pd.Timestamp(cfg.dates.history_start),
                            pd.Timestamp(cfg.dates.cutoff), cfg.payment_types)
    daily, s_out = q.flag_outages(daily)
    curated = {
        "resorts": resorts,
        "calendar": q.clean_calendar(raw["calendar"]),
        "members": members,
        "bookings": bookings,
        "daily_occupancy": daily,
        "token_txn": txn,
        "exchanges": q.clean_exchanges(raw["exchanges"]),
        "loyalty_events": q.clean_loyalty(raw["loyalty_events"]),
    }
    return curated, s_book + s_txn + s_mem + [s_out]


def write_curated(cfg: DataConfig, curated: dict[str, pd.DataFrame]) -> Path:
    for name, df in curated.items():
        write_parquet(df, cfg.p.curated, name)
    db_path = cfg.p.duckdb
    db_path.unlink(missing_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        for name in curated:
            pq = (cfg.p.curated / f"{name}.parquet").as_posix()
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet('{pq}')")
    finally:
        con.close()
    return db_path


def build_report(cfg: DataConfig, raw: dict[str, pd.DataFrame],
                 curated: dict[str, pd.DataFrame], steps: list[q.Step]) -> Path:
    manifest_path = cfg.p.labels / "dq_manifest.parquet"
    manifest = pd.read_parquet(manifest_path) if manifest_path.exists() else None
    labels_path = cfg.p.labels / "fraud_labels.parquet"

    counts = pd.DataFrame([
        {"table": t, "raw_rows": len(raw[t]) if t in raw else "-",
         "curated_rows": len(curated[t])} for t in curated
    ])
    viol = []
    for t in ["bookings", "token_txn", "members"]:
        before, _ = count_violations(t, q.naive_load(t, raw[t]))
        after, _ = count_violations(t, curated[t])
        viol.append({"table": t, "violations_before": before, "violations_after": after})
    for t in ["resorts", "calendar", "daily_occupancy", "exchanges", "loyalty_events"]:
        viol.append({"table": t, "violations_before": "-",
                     "violations_after": count_violations(t, curated[t])[0]})
    _, book_detail = count_violations("bookings", q.naive_load("bookings", raw["bookings"]))

    steps_df = pd.DataFrame([vars(s) | {"detected": s.detected} for s in steps])
    recon = reconcile(steps_df, manifest)

    d = curated["daily_occupancy"]
    clean_d = d[~d["is_outage"] & ~d["is_outage_adjacent"]]
    kpi = (clean_d.merge(curated["resorts"][["resort_id", "region"]], on="resort_id")
           .groupby("region")
           .agg(resorts=("resort_id", "nunique"), avg_occupancy=("occupancy", "mean"),
                avg_adr=("adr", "mean"), avg_revpar=("revpar", "mean"))
           .round(3).reset_index())

    sections = [
        Section("Summary",
                f"History {cfg.dates.history_start} to {cfg.dates.cutoff} (cutoff). "
                f"Seed {cfg.seed}. Raw extracts are cleaned with explicit rules; every rule "
                "is reconciled against the generator's manifest of injected issues.\n\n"
                "Fraud is deliberately NOT removed here - fraudulent records look valid and "
                "are left for the D3 detection models. Fraud labels live only in data/labels."),
        Section("Row counts", table=counts),
        Section("Schema validation (pandera)",
                "'Before' = raw CSV loaded naively (ISO dates only, errors coerced). "
                "'After' = curated table. Curated tables must have zero violations.",
                viol_df := pd.DataFrame(viol)),
        Section("Bookings - violations before cleaning, by check", table=book_detail.head(20)),
        Section("Cleaning rules: injected vs detected",
                "recall = injected issues caught; precision = detections that were real issues.",
                recon),
        Section("Curated occupancy by region (outage days excluded)", table=kpi),
        Section("Channel mix: peak vs off-peak days",
                "Share of occupied room-nights by payment type, and value to GRI per room-night. "
                "Peak = days at >= 95% occupancy. Cash demand spikes at peaks, while exchange "
                "and token guests book months ahead - the inventory-allocation opportunity.",
                _channel_mix(clean_d, cfg.payment_types)),
    ]
    ta_path = cfg.p.labels / "turned_away_demand.parquet"
    if ta_path.exists():
        ta = pd.read_parquet(ta_path)
        hist = ta[ta["period"] == "history"]
        sold = clean_d[[f"rooms_{p}" for p in cfg.payment_types]].sum().sum()
        tab = (hist.groupby("payment_type")["room_nights"].sum().reindex(cfg.payment_types)
               .fillna(0).astype(int).rename("turned_away_room_nights").reset_index())
        tab["pct_of_sold"] = (tab["turned_away_room_nights"] / sold * 100).round(2)
        sections.append(Section(
            "Hidden demand (hidden truth - used only to score D1, never a model input)",
            f"{int(hist['room_nights'].sum()):,} room-nights were requested but refused because "
            f"the resort was full ({hist['date'].nunique()} distinct dates). Sold-out days are "
            f"{(clean_d['occupancy'] >= 0.999).mean():.1%} of resort-days.", tab))
    if labels_path.exists():
        fl = pd.read_parquet(labels_path)
        sections.append(Section(
            "Fraud retained for D3 (labels hidden from curated data)",
            table=fl.groupby(["entity_type", "fraud_type"]).size()
            .reset_index(name="labelled_records")))
    if any(v["violations_after"] not in (0, "-") for v in viol):
        log.warning("curated data still has schema violations: %s", viol_df)
    return write_report(sections, cfg.p.reports)


def _channel_mix(daily: pd.DataFrame, payment_types: list[str]) -> pd.DataFrame:
    rows = []
    for label, part in [("peak (>=95%)", daily[daily["occupancy"] >= 0.95]),
                        ("off-peak (<70%)", daily[daily["occupancy"] < 0.70])]:
        sold = part["rooms_sold"].sum()
        row = {"days": label, "resort_days": len(part)}
        for p in payment_types:
            row[f"{p}_share"] = round(part[f"rooms_{p}"].sum() / max(sold, 1), 3)
        row["net_value_per_room_night"] = round(part["net_revenue"].sum() / max(sold, 1), 1)
        row["cash_adr"] = round(part["cash_adr"].mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def run(cfg: DataConfig, stage: str = "all") -> dict[str, pd.DataFrame] | None:
    t0 = time.perf_counter()
    if stage in ("generate", "all"):
        from resortgpt.data.generator import generate_and_write
        generate_and_write(cfg)
    if stage in ("clean", "all"):
        raw = load_raw(cfg)
        curated, steps = clean_all(cfg, raw)
        for name, df in curated.items():  # hard gate: curated data must satisfy the schema
            SCHEMAS[name].validate(df, lazy=True)
        db = write_curated(cfg, curated)
        rep = build_report(cfg, raw, curated, steps)
        log.info("curated -> %s | duckdb -> %s | report -> %s", cfg.p.curated, db, rep)
        log.info("pipeline finished in %.1fs", time.perf_counter() - t0)
        return curated
    log.info("pipeline finished in %.1fs", time.perf_counter() - t0)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="ResortGPT data pipeline")
    ap.add_argument("stage", nargs="?", default="all", choices=["generate", "clean", "all"])
    ap.add_argument("--config", default=None, help="path to data.yaml")
    args = ap.parse_args()
    cfg = load_data_config(args.config) if args.config else load_data_config()
    run(cfg, args.stage)


if __name__ == "__main__":
    main()
