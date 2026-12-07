"""Domain 3 pipeline: token health, fraud cases and member segments.

    python -m resortgpt.tokens.pipeline          (or .\\scripts\\run.ps1 tokens / make tokens)

Reads the shared curated data (run the data pipeline first). Writes ``data/tokens/*.parquet``
for the app and ``reports/d3/metrics.json`` + ``d3_tokens.md``.
"""

from __future__ import annotations

import json
import time

import pandas as pd

from resortgpt.common.config import project_root
from resortgpt.common.io import ensure_dir, write_parquet
from resortgpt.common.logging import get_logger
from resortgpt.tokens import fraud as F
from resortgpt.tokens import metrics as M
from resortgpt.tokens import segments as S
from resortgpt.tokens.data_loader import load_config, load_data, load_labels

log = get_logger(__name__)


def run(cfg: dict | None = None, dcfg=None) -> dict:
    t0 = time.perf_counter()
    cfg = cfg or load_config()
    out_dir = ensure_dir(project_root() / cfg["paths"]["out"])
    rep_dir = ensure_dir(project_root() / cfg["paths"]["reports"])
    d = load_data(cfg, dcfg)
    labels = load_labels(dcfg)
    usd = cfg["token_economics"]["usd_per_token"]

    monthly = M.monthly_flows(d.tx)
    k = M.kpis(d, monthly, usd)
    health, parts = M.health_score(k)
    forecast = M.redemption_forecast(monthly)
    log.info("token health %.0f/100, liability %.1fM RT", health, k["liability_rt"] / 1e6)

    fr = F.run(d, cfg, labels["fraud"])
    alerts = fr["tx"].loc[fr["tx"]["is_alert"], ["txn_id", "member_id", "ts", "type", "subtype", "amount_rt",
                                                 "usd_value", "partner_id", "counterparty_id", "device_id",
                                                 "ip_country", "risk_score", "risk_tier", "reasons"]]
    seg = S.segment(d, cfg, labels["personas"])
    combined = fr["eval"].set_index("method").loc["Combined risk score"]
    log.info("fraud: %d cases, precision %.2f recall %.2f; segments purity %.2f",
             len(fr["cases"]), combined["precision"], combined["recall"], seg["quality"]["purity"])

    tables = {"monthly_flows": monthly, "health_components": parts, "redemption_forecast": forecast,
              "fraud_alerts": alerts.assign(risk_tier=alerts["risk_tier"].astype(str)),
              "fraud_cases": fr["cases"], "fraud_eval": fr["eval"], "fraud_by_type": fr["by_type"],
              "segments": seg["summary"], "member_segments": seg["members"][["member_id", "segment"]]}
    for name, df in tables.items():
        write_parquet(df, out_dir, name)

    metrics = {**{f"kpi_{a}": float(b) for a, b in k.items()}, "health_score": health,
               "fraud_precision": float(combined["precision"]), "fraud_recall": float(combined["recall"]),
               "fraud_pr_auc": float(combined["pr_auc"]), "fraud_cases": len(fr["cases"]),
               "fraud_usd_caught": float(combined["usd_fraud_caught"]),
               "fraud_usd_total": float(combined["usd_fraud_total"]),
               "segment_purity": seg["quality"]["purity"], "segment_ari": seg["quality"]["adjusted_rand"],
               "runtime_s": time.perf_counter() - t0}
    for folder in (rep_dir, out_dir):
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _report(rep_dir, k, health, parts, fr, seg)
    log.info("D3 done in %.0fs -> %s", metrics["runtime_s"], out_dir)
    return {"metrics": metrics, **tables}


def _report(rep_dir, k, health, parts, fr, seg) -> None:
    def md(df: pd.DataFrame) -> str:
        df = df.round(3)
        rows = [" | ".join(map(str, df.columns)), " | ".join("---" for _ in df.columns)]
        rows += [" | ".join(map(str, r)) for r in df.itertuples(index=False)]
        return "\n".join(f"| {r} |" for r in rows)

    lines = [
        "# D3 Resort Token health, fraud and segments", "",
        f"Health score **{health:.0f}/100**. Liability {k['liability_rt']:,.0f} RT; last 12 months: issued "
        f"{k['issued_12m_rt']:,.0f}, burned {k['burned_12m_rt']:,.0f} (burn/earn {k['burn_to_earn_12m']:.2f}), "
        f"breakage {k['breakage_rate_12m']:.1%}; {k['months_of_liability']:.1f} months of liability.", "",
        "## Health score components", md(parts), "",
        "## Fraud detection (scored on the last 12 months with hidden labels)", md(fr["eval"]), "",
        "### Recall by fraud pattern", md(fr["by_type"]), "",
        "## Segments", f"Recovery of hidden personas: purity {seg['quality']['purity']:.1%}, "
        f"adjusted Rand {seg['quality']['adjusted_rand']:.2f}.", "", md(seg["summary"]), "",
    ]
    (rep_dir / "d3_tokens.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run()
