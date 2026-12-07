from __future__ import annotations

import pandas as pd
import pytest

from resortgpt.tokens import fraud as F
from resortgpt.tokens import metrics as M
from resortgpt.tokens.data_loader import load_config, load_data, load_labels, txn_fraud_truth


@pytest.fixture(scope="module")
def tokens(pipeline_run):
    dcfg, _ = pipeline_run
    cfg = load_config()
    return cfg, dcfg, load_data(cfg, dcfg), load_labels(dcfg)


def test_ledger_balances_are_consistent(tokens):
    _, _, d, _ = tokens
    tx = d.tx
    assert (tx["balance_after"] - tx["balance_before"] == tx["signed_rt"]).all()
    # balances come out of the ledger: allow only small drift from rows removed by cleaning
    assert (tx["balance_after"] < -2000).mean() < 0.001
    assert d.members["balance_rt"].ge(0).all()


def test_health_score_and_kpis(tokens):
    _, _, d, _ = tokens
    monthly = M.monthly_flows(d.tx)
    k = M.kpis(d, monthly, 1.0)
    assert k["liability_rt"] > 0 and 0 <= k["breakage_rate_12m"] < 1
    score, parts = M.health_score(k)
    assert 0 <= score <= 100 and len(parts) == 4
    w = M.what_if(k, earn_promo_pct=0.2)
    assert w["liability_rt"] >= k["liability_rt"]           # a promotion adds liability


def test_fraud_rules_beat_chance_and_labels_are_not_features(tokens):
    cfg, _, d, lab = tokens
    cfg = {**cfg, "test_start": "2025-01-01"}
    r = F.run(d, cfg, lab["fraud"])
    tx = r["tx"]
    assert "is_fraud" not in tx and "fraud_type" not in tx   # truth joined only in evaluate()
    truth = txn_fraud_truth(tx, lab["fraud"]).notna()
    base_rate = truth.mean()
    alerts = tx["is_alert"]
    assert truth[alerts].mean() > 10 * base_rate             # alerts are far richer in fraud
    assert not r["cases"].empty and r["cases"]["usd_at_risk"].is_monotonic_decreasing


def test_structuring_rule():
    rules = load_config()["fraud_rules"]
    ts = pd.to_datetime(["2026-01-01 10:00", "2026-01-01 12:00", "2026-01-02 09:00", "2026-03-01 09:00"])
    tx = pd.DataFrame({"member_id": "M1", "ts": ts, "type": "redeem", "amount_rt": [4800, 4900, 4700, 4800]})
    tx["near_thr"] = 1.0
    n = F._rolling_sum(tx, "near_thr", rules["structuring_window"])
    assert n.tolist() == [1, 2, 3, 1]                         # 3 within 3 days, then reset
