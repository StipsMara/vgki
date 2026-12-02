"""Učitavanje konfiguracije eksperimenta (configs/default.yaml)."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("data_dir", "cache_dir", "results_dir", "figures_dir"):
        cfg[key] = (ROOT / cfg[key]).resolve()
    return cfg
