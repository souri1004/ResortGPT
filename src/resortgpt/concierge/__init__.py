"""AI Vacation Concierge (Domain 2): grounded RAG + specialist agents + memory.

Layers (each in its own sub-package, never reaching across):
    ingest/    documents -> chunks -> index        (offline)
    retrieve/  query -> filters -> hybrid search -> rerank
    generate/  prompts, synthesis, citations, guardrails
    tools/     typed, read-only data access with access control
    agents/    router, specialists, orchestration graph
    memory/    sessions, history, member preferences
"""
