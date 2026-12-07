"""The tier rules exist twice: configs/loyalty.yaml (used by code) and the loyalty guide (used by
retrieval). If someone edits one and not the other, the concierge would contradict itself."""

import re

from resortgpt.common.config import load_yaml


def test_loyalty_guide_matches_config(cfg):
    guide = (cfg.path("docs_dir") / "loyalty_program_guide.md").read_text(encoding="utf-8")
    loyalty = load_yaml(cfg.path("loyalty"))
    for tier in loyalty["tiers"]:
        req = tier["requirements"]
        if req:
            row = next(line for line in guide.splitlines() if line.startswith(f"| {tier['name']} |"))
            assert f"{req['qualifying_points_12m']:,}" in row
            assert f"{req['qualifying_nights_12m']} qualifying nights" in row
            if req.get("min_tenure_years"):
                assert f"{req['min_tenure_years']} years" in row
    fees = next(line for line in guide.splitlines() if line.startswith("| Exchange fee"))
    assert re.findall(r"\d+", fees) == [str(t["exchange_fee_usd"]) for t in loyalty["tiers"] if t["exchange_fee_usd"]]
