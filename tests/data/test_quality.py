from __future__ import annotations

import numpy as np
import pandas as pd

from resortgpt.data import quality as q
from resortgpt.data.report import reconcile
from resortgpt.data.schemas import SCHEMAS


def test_parse_dates_mixed():
    s = pd.Series(["2025-03-04", "04/03/2025", None, "garbage"])
    parsed, used = q.parse_dates_mixed(s)
    assert parsed.iloc[0] == parsed.iloc[1] == pd.Timestamp("2025-03-04")
    assert used.tolist() == [False, True, False, False]
    assert parsed.iloc[2:].isna().all()


def _raw_bookings() -> pd.DataFrame:
    base = dict(member_id="M1", resort_id="R001", booking_date="2025-01-01",
                checkin="2025-02-01", checkout="2025-02-08", nights="7", room_type="1br",
                guests="2", adr="200.0", channel="owner", payment_type="owner",
                status="confirmed", cancel_date=None, revenue="1400.0", tokens_redeemed="0",
                rate_plan="flexible")
    rows = [dict(base, booking_id=f"B{i:08d}", member_id=f"M{i}") for i in range(1, 21)]
    rows[1].update(adr=None, revenue=None)                       # missing
    rows[2].update(adr="-200.0")                                 # negative
    rows[3].update(adr="20000.0")                                # x100 typo
    rows[4].update(checkin="2025-02-08", checkout="2025-02-01")  # swapped
    rows[5].update(channel=" OWNER ")                            # messy
    rows[6].update(checkin="01/02/2025")                         # day-first date
    rows[7].update(resort_id="R999")                             # orphan
    rows.append(dict(rows[0]))                                   # exact duplicate
    rows.append(dict(rows[8], booking_id="B90000001"))           # near duplicate
    return pd.DataFrame(rows)


def test_clean_bookings_rules():
    resorts = pd.DataFrame({"resort_id": ["R001"]})
    df, steps = q.clean_bookings(_raw_bookings(), resorts)
    found = {s.issue: s.record_ids for s in steps}
    assert found["missing_adr"] == ["B00000002"]
    assert found["negative_adr"] == ["B00000003"]
    assert found["adr_typo_x100"] == ["B00000004"]
    assert found["checkout_before_checkin"] == ["B00000005"]
    assert found["messy_categories"] == ["B00000006"]
    assert found["mixed_date_format"] == ["B00000007"]
    assert found["orphan_resort_id"] == ["B00000008"]
    assert found["exact_duplicate"] == ["B00000001"]
    assert found["near_duplicate"] == ["B90000001"]
    assert len(df) == 19
    assert (df["adr"] == 200.0).all()
    assert (df["revenue"] == 1400.0).all()
    assert (df["checkout"] > df["checkin"]).all()


def test_flag_outages_marks_zero_runs_only():
    dates = pd.date_range("2025-01-01", periods=60)
    sold = np.full(60, 40)
    sold[20:30] = 0
    sold[45] = 0  # a single zero day is not an outage
    daily = pd.DataFrame({"resort_id": "R001", "date": dates, "rooms_sold": sold,
                          "occupancy": sold / 50})
    out, step = q.flag_outages(daily)
    assert out["is_outage"].sum() == 10
    assert step.detected == 10
    assert not out.loc[45, "is_outage"]


def test_curated_tables_pass_schemas(pipeline_run):
    _, cur = pipeline_run
    for name, df in cur.items():
        SCHEMAS[name].validate(df, lazy=True)


def test_every_injected_issue_is_caught(pipeline_run):
    cfg, cur = pipeline_run
    from resortgpt.data.pipeline import clean_all, load_raw

    _, steps = clean_all(cfg, load_raw(cfg))
    manifest = pd.read_parquet(cfg.p.labels / "dq_manifest.parquet")
    steps_df = pd.DataFrame([vars(s) | {"detected": s.detected} for s in steps])
    recon = reconcile(steps_df, manifest).dropna(subset=["injected"])
    assert len(recon) >= 13
    assert (recon["recall"] == 1.0).all(), recon
    assert (recon["precision"] >= 0.99).all(), recon


def test_daily_occupancy_within_capacity(pipeline_run):
    _, cur = pipeline_run
    d = cur["daily_occupancy"]
    assert (d["rooms_sold"] <= d["rooms_available"]).all()
    assert d["occupancy"].between(0, 1).all()


def test_report_written(pipeline_run):
    cfg, _ = pipeline_run
    assert (cfg.p.reports / "data_quality.html").exists()
    assert "injected vs detected" in (cfg.p.reports / "data_quality.md").read_text()
