"""Load the project configuration."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Read config.yaml and turn its data directory into an absolute path."""
    with open(path or ROOT / "config.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["data"]["dir"] = str(ROOT / config["data"]["dir"])
    return config
