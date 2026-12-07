"""Platform & quality (D4): model accuracy, RAG evaluation, MLflow runs, data quality.

``platform:read`` (ML admin) sees everything; ``platform:read:cost`` (finance) sees cost and
latency only.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from resortgpt.common.config import project_root
from resortgpt.ui import auth
from resortgpt.ui import data as D


def _cost_section(rag: dict, m: dict) -> None:
    st.subheader("Cost and latency")
    p = rag.get("pipeline", {})
    llm = p.get("llm", "unknown")
    k = st.columns(4)
    k[0].metric("Concierge LLM", llm.split(" ")[0], border=True)
    k[1].metric(
        "API cost per answer", "$0.00" if llm.startswith("offline") else "see provider bill", border=True
    )
    if p:
        k[2].metric(
            "Answer latency p50",
            f"{p['latency_p50_ms']:,.0f} ms",
            f"p95 {p['latency_p95_ms']:,.0f} ms",
            delta_color="off",
            border=True,
        )
    if m.get("runtime_s"):
        k[3].metric(
            "Forecast pipeline run",
            f"{m['runtime_s'] / 60:,.1f} min",
            "local CPU, no GPU",
            delta_color="off",
            border=True,
        )
    st.caption(
        "The concierge runs offline (deterministic, fact-based answers) unless an API key is set in "
        "`.env`; then each answer is one router call plus one writer call."
    )


def platform_page() -> None:
    user = auth.require("platform")
    full = "platform:read" in user.permissions
    st.title("Platform & quality")
    rag, m = D.rag_eval(), D.d1_metrics()
    if not full:
        _cost_section(rag, m)
        return

    st.subheader("Forecast models (D1)")
    if m:
        k = st.columns(4)
        k[0].metric(
            "Holdout WAPE (LightGBM)",
            f"{m['holdout_lightgbm_occ_wape']:.1%}",
            f"{(m['holdout_lightgbm_occ_wape'] - m['holdout_pickup_occ_wape']) * 100:+.1f} pts vs pickup",
            delta_color="inverse",
            border=True,
        )
        k[1].metric(
            "P10-P90 coverage",
            f"{m['holdout_lightgbm_coverage']:.0%}",
            "target 80%",
            delta_color="off",
            border=True,
        )
        k[2].metric(
            "Cancellation AUC (out of time)",
            f"{m['cancel_oot_auc']:.3f}",
            f"flat rate {m['cancel_oot_auc_flat']:.3f}",
            delta_color="off",
            border=True,
        )
        k[3].metric(
            "Hidden demand: estimate / truth",
            f"{m['unc_hist_ratio_est_to_true']:.2f}x",
            f"corr {m['unc_hist_corr_resort_night']:.2f}",
            delta_color="off",
            border=True,
        )
        if m.get("holdout_lightgbm_coverage", 1) < 0.75:
            st.warning(
                "The P10-P90 band is too narrow (coverage below 80%): intervals should be widened "
                "or recalibrated before pricing decisions rely on them."
            )
    else:
        D.missing_d1()

    st.subheader("Concierge RAG evaluation (D2)")
    p = rag.get("pipeline")
    if p:
        k = st.columns(4)
        k[0].metric(
            "Answer accuracy",
            f"{p['answer_accuracy']:.1%}",
            f"{p['n']} questions",
            delta_color="off",
            border=True,
        )
        k[1].metric("Correct 'I don't know'", f"{p['abstention']:.0%}", border=True)
        k[2].metric("Answers with citations", f"{p['cited_rate']:.0%}", border=True)
        k[3].metric("Grounded answers", f"{p['grounded_rate']:.1%}", border=True)
        cats = pd.DataFrame([{"category": c, "passed": v} for c, v in p.get("by_category", {}).items()])
        left, right = st.columns(2)
        left.dataframe(cats, hide_index=True, width="stretch")
        if rag.get("ablation"):
            right.markdown("**Retrieval ablation**")
            ab = rag["ablation"]
            right.dataframe(
                pd.DataFrame(ab).round(3) if isinstance(ab, list) else pd.DataFrame(ab).T,
                hide_index=True,
                width="stretch",
            )
        st.caption(
            f"Retrieval: {p.get('embedder')} embeddings + {p.get('relevance')} reranker. "
            "Re-run with `python evals/rag/run_eval.py` after changing documents or prompts."
        )
    else:
        st.info("No RAG evaluation results found in `evals/rag/results.json`.")

    _cost_section(rag, m)

    st.subheader("Experiment tracking (MLflow)")
    runs = D.mlflow_runs()
    if runs.empty:
        st.info(
            "No MLflow runs yet. `.\\scripts\\run.ps1 forecast` logs one; "
            "open `.\\scripts\\run.ps1 mlflow-ui`."
        )
    else:
        cols = [
            c
            for c in [
                "experiment",
                "run_name",
                "status",
                "started",
                "minutes",
                "holdout_lightgbm_occ_wape",
                "holdout_lightgbm_coverage",
                "cancel_oot_auc",
            ]
            if c in runs
        ]
        st.dataframe(
            runs[cols],
            hide_index=True,
            width="stretch",
            column_config={
                "started": st.column_config.DatetimeColumn("Started", format="DD MMM HH:mm"),
                "minutes": st.column_config.NumberColumn("Minutes", format="%.1f"),
            },
        )

    dq = project_root() / "reports" / "data_quality.md"
    if dq.exists():
        with st.expander("Data quality report"):
            st.markdown(dq.read_text(encoding="utf-8"))
