"""Shared fixtures: a small, fast configuration and a pipeline run built once per session."""

from __future__ import annotations

from pathlib import Path

import pytest

from resortgpt.common.config import DataConfig, load_data_config

SMALL = {
    "resorts": {"per_region": {"Hawaii": 2, "Caribbean": 1, "Europe": 1, "Asia": 1,
                               "US Mainland": 1}},
    "members": {"count": 800},
    "fraud": {
        "account_takeover": {"members": 4},
        "token_farming_rings": {"rings": 2, "ring_size": [4, 6]},
        "structuring": {"members": 3, "txns": [6, 10]},
        "partner_collusion": {"partner_id": "P07", "members": 10},
        "dormant_reactivation": {"members": 4, "dormant_months": 13},
        "booking_point_farming": {"members": 2, "bookings": [8, 12]},
    },
}


def small_config(root: Path) -> DataConfig:
    paths = {k: str(root / k) for k in ["raw", "curated", "labels", "reports"]}
    paths["duckdb"] = str(root / "curated" / "test.duckdb")
    return load_data_config(overrides={**SMALL, "paths": paths})


@pytest.fixture(scope="session")
def cfg(tmp_path_factory: pytest.TempPathFactory) -> DataConfig:
    return small_config(tmp_path_factory.mktemp("data"))


@pytest.fixture(scope="session")
def pipeline_run(cfg: DataConfig):
    """Run generate + clean once; returns (cfg, curated tables)."""
    from resortgpt.data.pipeline import run

    curated = run(cfg, "all")
    return cfg, curated
