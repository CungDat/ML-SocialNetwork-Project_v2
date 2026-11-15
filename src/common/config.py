"""Nạp config YAML. Mọi tham số/ngưỡng đi qua đây, không hard-code."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str) -> dict[str, Any]:
    """load_config("data") -> configs/data.yaml."""
    path = ROOT / "configs" / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Không thấy config: {path}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)
