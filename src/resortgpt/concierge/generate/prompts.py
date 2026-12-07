"""Prompts live in configs/prompts/*.yaml, not in code, so they can be versioned and tuned
without touching Python. Each file has: version, system, user (a str.format template)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    system: str
    user: str

    def render(self, **values) -> str:
        return self.user.format(**values)


@lru_cache(maxsize=None)
def load_prompt(prompts_dir: Path, name: str) -> Prompt:
    data = yaml.safe_load((prompts_dir / f"{name}.yaml").read_text(encoding="utf-8"))
    return Prompt(name=name, version=str(data["version"]), system=data["system"].strip(), user=data["user"])
