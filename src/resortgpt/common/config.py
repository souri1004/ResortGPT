"""Typed loading of YAML configuration files.

All tunable numbers live in ``configs/*.yaml``; this module validates them with
pydantic so a typo fails fast instead of silently producing odd data.
"""

from __future__ import annotations

import copy
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Dates(BaseModel):
    history_start: date
    cutoff: date
    holdout_end: date
    calendar_end: date

    @model_validator(mode="after")
    def _ordered(self) -> Dates:
        if not (self.history_start < self.cutoff < self.holdout_end <= self.calendar_end):
            raise ValueError("dates must satisfy history_start < cutoff < holdout_end <= calendar_end")
        return self


class Paths(BaseModel):
    raw: Path
    curated: Path
    labels: Path
    reports: Path
    duckdb: Path

    def resolved(self, root: Path) -> Paths:
        """Return a copy with every relative path anchored at ``root``."""
        return Paths(**{k: (v if v.is_absolute() else root / v) for k, v in self})


class RegimeShift(BaseModel):
    region: str
    start: date
    uplift: float


class Resorts(BaseModel):
    per_region: dict[str, int]
    room_count: tuple[int, int]
    base_occupancy: tuple[float, float]
    tier_mix: dict[str, float]
    base_adr: dict[str, float]
    brands: list[str]
    partner_brands: list[str]


class Demand(BaseModel):
    yoy_growth: float
    noise_sd: float
    noise_ar: float
    price_elasticity: float
    price_index_sd: float
    adr_inflation: float
    adr_season_pass_through: float
    regime_shift: RegimeShift
    local_events_per_region_per_year: int
    local_event_uplift: float


class Distribution(BaseModel):
    values: list[Any]
    probs: list[float]

    @model_validator(mode="after")
    def _sums_to_one(self) -> Distribution:
        if len(self.values) != len(self.probs) or abs(sum(self.probs) - 1) > 1e-6:
            raise ValueError("values/probs length mismatch or probs do not sum to 1")
        return self


class RoomTypes(Distribution):
    adr_mult: list[float]


class Channel(BaseModel):
    payment_type: str
    share: float
    lead_mean: float
    cancel_mult: float
    season_exponent: float
    member: bool
    revenue_share: float = 0.0
    fee: float = 0.0

    def net_value(self, revenue: float) -> float:
        """Value of one booking to GRI: a flat fee if set, else a share of room revenue."""
        return self.fee if self.fee else revenue * self.revenue_share


class Owners(BaseModel):
    weeks_owned: dict[str, tuple[int, int]]
    usage_rate: float
    dormant_usage_rate: float


class Cancellation(BaseModel):
    base_rate: float
    per_lead_day: float
    max_rate: float


class Members(BaseModel):
    count: int
    tier_mix: dict[str, float]
    ownership_points_median: dict[str, float]
    join_start: date


class Persona(BaseModel):
    share: float
    redeem_per_year: float
    purchase_per_year: float
    partner_share: float


class Promotion(BaseModel):
    name: str
    start: date
    end: date
    purchase_mult: float


class Tokens(BaseModel):
    usd_per_token: float
    grant_ratio: float
    stay_earn_rate: float
    expiry_months: int
    review_threshold_rt: float
    partner_ids: list[str]
    personas: dict[str, Persona]
    promotions: list[Promotion]
    transfer_senders_share: float


class Exchanges(BaseModel):
    requests_per_member_per_year: float
    partner_share: float


class Outage(BaseModel):
    days: int
    start: date


class DataQuality(BaseModel):
    bookings: dict[str, float]
    token_txn: dict[str, float]
    members: dict[str, float]
    outage: Outage


class Fraud(BaseModel):
    account_takeover: dict[str, Any]
    token_farming_rings: dict[str, Any]
    structuring: dict[str, Any]
    partner_collusion: dict[str, Any]
    dormant_reactivation: dict[str, Any]
    booking_point_farming: dict[str, Any]


class DataConfig(BaseModel):
    """Root model for ``configs/data.yaml``."""

    seed: int = 42
    dates: Dates
    paths: Paths
    resorts: Resorts
    demand: Demand
    los: Distribution
    channels: dict[str, Channel]
    owners: Owners
    cancellation: Cancellation
    room_types: RoomTypes
    members: Members
    tokens: Tokens
    exchanges: Exchanges
    data_quality: DataQuality
    fraud: Fraud
    root: Path = Field(default=PROJECT_ROOT, exclude=True)

    @property
    def payment_types(self) -> list[str]:
        """Distinct payment types in config order (owner, exchange, tokens, cash)."""
        return list(dict.fromkeys(c.payment_type for c in self.channels.values()))

    @property
    def p(self) -> Paths:
        """Absolute paths anchored at the project root."""
        return self.paths.resolved(self.root)


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], val)
        else:
            out[key] = val
    return out


def load_data_config(
    path: str | Path = PROJECT_ROOT / "configs" / "data.yaml",
    overrides: dict[str, Any] | None = None,
) -> DataConfig:
    """Load and validate the data config, optionally deep-merging ``overrides``."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if overrides:
        raw = _deep_update(raw, overrides)
    return DataConfig(**raw)


# ======================================================================= concierge (Domain 2)
# A light dict-based loader for configs/concierge.yaml: Config.get_in(...) for nested values and
# Config.path(...) for paths under `paths:`, resolved against the project root.


@lru_cache(maxsize=1)
def project_root() -> Path:
    """The folder that holds pyproject.toml (works from any working directory)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    with p.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def deep_merge(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config(dict):
    """A dict with helpers for nested access and path resolution."""

    def get_in(self, *keys: str, default: Any = None) -> Any:
        node: Any = self
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, key: str) -> Path:
        """Resolve a key under `paths:` to an absolute path."""
        raw = self["paths"][key]
        p = Path(raw)
        return p if p.is_absolute() else project_root() / p


def load_config(path: str | Path = "configs/concierge.yaml", overrides: dict[str, Any] | None = None) -> Config:
    return Config(deep_merge(load_yaml(path), overrides))
