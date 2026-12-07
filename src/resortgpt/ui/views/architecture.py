"""Domain 4 enterprise platform design for the guided demo."""

import streamlit as st

from resortgpt.common.config import project_root
from resortgpt.ui import auth


def architecture_page() -> None:
    user = auth.require("platform")
    if "platform:read" not in user.permissions:
        st.stop()
    st.title("Enterprise AI platform")
    st.caption("Technology office / Proposed Azure architecture")
    st.write("GRI teams duplicate data pipelines and release controls. A shared platform lets "
             "each team own its workload while using the same data, identity and monitoring.")
    flow, operations, evidence = st.tabs(["Architecture", "Release and operate", "Local evidence"])
    with flow:
        st.graphviz_chart("""
        digraph platform {
          graph [rankdir=TB, bgcolor="transparent", nodesep=0.24, ranksep=0.32, pad=0.12]
          node [shape=box, style="rounded,filled", fontname="Arial", fontsize=15,
                color="#b3d1c8", fillcolor="#e8f3ee", fontcolor="#163c38", margin="0.18,0.12"]
          edge [color="#588479", arrowsize=0.65]
          sources [label="Bookings, CRM, token ledger and policies"]
          ingest [label="Data Factory + Event Hubs"]
          lake [label="Databricks lakehouse / Unity Catalog", fillcolor="#155c53", fontcolor="white"]
          d1 [label="D1 / Forecasts\nScheduled batch jobs"]
          d2 [label="D2 / Concierge\nAzure AI Search + Azure OpenAI"]
          d3 [label="D3 / Token risk\nReal-time scoring on AKS"]
          gateway [label="API Management / role-scoped applications"]
          sources -> ingest -> lake
          lake -> {d1 d2 d3}
          {d1 d2 d3} -> gateway
        }""", width="stretch")
    with operations:
        for title, body in [
            ("Release and rollback", "Version data, models, prompts and tools. Compare a candidate with the current release using backtests and golden questions. Approve a canary rollout and roll back on a quality regression."),
            ("Monitor and retrain", "Track service latency, data drift, model accuracy, answer grounding and business impact. Confirm drift against delayed outcomes before promoting a retrained model."),
            ("Governance and security", "Unity Catalog records lineage. Entra ID, managed identities and Key Vault control access. Log agent tool calls and require human approval for high-risk decisions."),
            ("Reliability and cost", "Use regional deployments with residency controls and failover. Meter gateway traffic by team, apply token quotas, cache repeated requests and autoscale capacity."),
        ]:
            with st.expander(title):
                st.write(body)
    with evidence:
        st.markdown("**Working in this demo**")
        st.write("Curated Parquet and DuckDB feed the analytics pipelines. The dashboard applies role scopes. "
                 "The Quality screen reads saved forecast metrics and concierge evaluation results.")
        st.markdown("**Production design**")
        st.write("Azure deployment, regional failover, automated promotion and gateway quotas are proposed in the architecture.")
        design = project_root() / "docs" / "architecture" / "D4_PLATFORM_ARCHITECTURE.md"
        st.download_button("Download full architecture", design.read_bytes(),
                           file_name=design.name, mime="text/markdown")
