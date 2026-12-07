from resortgpt.concierge.ingest.chunking import chunk_documents
from resortgpt.concierge.ingest.loaders import load_documents


def test_tables_are_never_split(cfg):
    docs = load_documents(cfg.path("docs_dir"))
    chunks = chunk_documents(docs)
    tiers = [c for c in chunks if c.chunk_id == "loyalty_program_guide#tier-requirements"]
    assert len(tiers) == 1
    assert "| Silver" in tiers[0].text and "| Platinum" in tiers[0].text


def test_every_chunk_knows_its_section(cfg):
    chunks = chunk_documents(load_documents(cfg.path("docs_dir")))
    assert all(c.section_path.startswith(c.title) for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks), "chunk ids must be unique"


def test_old_policy_version_is_superseded(cfg):
    chunks = chunk_documents(load_documents(cfg.path("docs_dir")))
    old = [c for c in chunks if c.doc_id == "resort_token_terms_v1"]
    new = [c for c in chunks if c.doc_id == "resort_token_terms"]
    assert old and all(c.superseded for c in old)
    assert new and not any(c.superseded for c in new)
