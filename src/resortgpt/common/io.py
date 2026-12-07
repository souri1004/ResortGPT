"""Small, explicit read/write helpers so every module stores data the same way."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(df: pd.DataFrame, directory: Path, name: str) -> Path:
    out = ensure_dir(directory) / f"{name}.csv"
    df.to_csv(out, index=False)
    return out


def read_csv_raw(directory: Path, name: str) -> pd.DataFrame:
    """Read a raw CSV with every column as string - parsing is the cleaner's job."""
    return pd.read_csv(directory / f"{name}.csv", dtype=str, keep_default_na=False, na_values=[""])


def write_parquet(df: pd.DataFrame, directory: Path, name: str) -> Path:
    out = ensure_dir(directory) / f"{name}.parquet"
    df.to_parquet(out, index=False)
    return out


def read_parquet(directory: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(directory / f"{name}.parquet")


def write_json(obj: Any, path: Path) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
