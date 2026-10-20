"""Read configs/models.yaml (the model registry, ADR-0010 and ADR-0011)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = ROOT / "configs" / "models.yaml"


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["models"]


def get_entry(key: str, path: Path = REGISTRY_PATH) -> dict[str, Any]:
    registry = load_registry(path)
    if key not in registry:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(sorted(registry))}")
    return registry[key]
