"""Markdown + HTML report writer (data-quality report, D1 forecast report)."""

from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from resortgpt.common.io import ensure_dir


@dataclass
class Section:
    title: str
    text: str = ""
    table: pd.DataFrame | None = None
    image: str | None = None  # file name relative to the report folder


def reconcile(steps_df: pd.DataFrame, manifest: pd.DataFrame | None) -> pd.DataFrame:
    """Compare detected record ids against injected ones (only possible with synthetic data)."""
    rows = []
    for r in steps_df.itertuples(index=False):
        injected = None
        tp = None
        if manifest is not None and not manifest.empty:
            inj = set(manifest.loc[(manifest["table"] == r.table)
                                   & (manifest["issue"] == r.issue), "record_id"])
            if inj or r.issue in set(manifest["issue"]):
                injected = len(inj)
                tp = len(inj & set(r.record_ids))
        recall = (tp / injected) if injected else None
        precision = (tp / r.detected) if (tp is not None and r.detected) else None
        rows.append({
            "table": r.table, "issue": r.issue, "action": r.action,
            "injected": injected, "detected": r.detected,
            "recall": None if recall is None else round(recall, 4),
            "precision": None if precision is None else round(precision, 4),
        })
    out = pd.DataFrame(rows)
    out["injected"] = out["injected"].astype("Int64")
    return out


def _md_table(df: pd.DataFrame) -> str:
    df = df.astype(object).where(df.notna(), "-")
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(sections: list[Section], out_dir: Path, name: str = "data_quality",
                 title: str = "ResortGPT - Data Quality Report") -> Path:
    ensure_dir(out_dir)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [f"# {title}\n\n_Generated {stamp}_\n"]
    h = [f"<h1>{html.escape(title)}</h1><p><em>Generated {stamp}</em></p>"]
    for s in sections:
        md.append(f"## {s.title}\n")
        h.append(f"<h2>{html.escape(s.title)}</h2>")
        if s.text:
            md.append(s.text + "\n")
            h.append("".join(f"<p>{html.escape(p)}</p>" for p in s.text.split("\n\n")))
        if s.table is not None and not s.table.empty:
            md.append(_md_table(s.table) + "\n")
            h.append(s.table.to_html(index=False, na_rep="-", border=0, classes="t"))
        if s.image:
            md.append(f"![{s.title}]({s.image})\n")
            h.append(f"<img src='{html.escape(s.image)}' style='max-width:100%'>")
    style = ("<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:2em auto;"
             "color:#222}table.t{border-collapse:collapse;margin:1em 0;font-size:14px}"
             "table.t th,table.t td{border-bottom:1px solid #ddd;padding:6px 10px;text-align:left}"
             "table.t th{background:#f4f6f8}h2{margin-top:2em;border-bottom:2px solid #eee}</style>")
    (out_dir / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    out = out_dir / f"{name}.html"
    out.write_text(f"<!doctype html><html><head><meta charset='utf-8'>{style}</head><body>"
                   + "\n".join(h) + "</body></html>", encoding="utf-8")
    return out
