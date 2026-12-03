"""Read configs/models.yaml (the model registry, ADR-0010 and ADR-0011).

Adapter entries (the Nemotron Spanish fine-tune): an entry with `adapter_of: <base key>` and an
`adapter: {path, fingerprint, scope}` block is a PEFT adapter over the base model's weights. At
load its base entry's fields are merged under its own, so `hf_id`, `revision`, `loader`,
`paradigm` and `trust_remote_code` stay single-sourced in the base and every consumer sees a
complete entry; the adapter key itself stays the key for loading, grouping and provenance. The
merged entry also carries `adapter_key` (the key itself), so a loader that only receives the
entry knows which adapter it loads. `resolve_base` maps an adapter key to its base key (profiles,
literal per-model tables).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = ROOT / "configs" / "models.yaml"

ADAPTER_SCOPE = "bidirectional"
# The only base an adapter may sit on: `load_nemotron` is the only loader that attaches adapters
# (models/nemotron_lora.py). Any other base would ignore the adapter and evaluate the base
# weights under the adapter key, and the `-ar` key never runs the bidirectional LoRA.
ADAPTER_BASE = "nemotron-labs-diffusion-3b"
ADAPTER_FIELDS = ("path", "fingerprint", "scope")
# Fields the base entry owns: an adapter entry may not restate them (single source).
BASE_ONLY_FIELDS = ("hf_id", "revision", "loader", "paradigm", "trust_remote_code", "adapter_key")


class AdapterError(ValueError):
    """An adapter entry or adapter directory that cannot be trusted: refused, never guessed."""


def _resolve_adapters(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    resolved: dict[str, dict[str, Any]] = {}
    for key, entry in raw.items():
        if "adapter_of" not in entry:
            if "adapter" in entry:
                raise AdapterError(f"{key}: an `adapter` block needs `adapter_of: <base key>`")
            resolved[key] = entry
            continue
        base_key = entry["adapter_of"]
        adapter = entry.get("adapter")
        if not isinstance(adapter, dict) or any(not adapter.get(f) for f in ADAPTER_FIELDS):
            raise AdapterError(
                f"{key}: `adapter_of` needs a complete `adapter` block "
                f"({', '.join(ADAPTER_FIELDS)}), got {adapter!r}"
            )
        if adapter["scope"] != ADAPTER_SCOPE:
            raise AdapterError(
                f"{key}: adapter scope must be {ADAPTER_SCOPE!r}, got {adapter['scope']!r}"
            )
        if base_key != ADAPTER_BASE:
            raise AdapterError(
                f"{key}: adapters are only supported over {ADAPTER_BASE!r} (the only loader "
                f"that attaches them), got adapter_of {base_key!r}"
            )
        base = raw.get(base_key)
        if base is None:
            raise AdapterError(f"{key}: base model {base_key!r} is not in the registry")
        if "adapter_of" in base:
            raise AdapterError(f"{key}: base {base_key!r} is itself an adapter; chains are refused")
        restated = [f for f in BASE_ONLY_FIELDS if f in entry]
        if restated:
            raise AdapterError(
                f"{key}: {', '.join(restated)} come from the base {base_key!r}; remove them"
            )
        resolved[key] = {**base, **entry, "adapter_key": key}
    return resolved


def load_registry(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every entry, adapter entries resolved (see the module doc). `path` defaults to
    `REGISTRY_PATH`, read at call time."""
    path = REGISTRY_PATH if path is None else path
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _resolve_adapters(data["models"])


def get_entry(key: str, path: Path | None = None) -> dict[str, Any]:
    registry = load_registry(path)
    if key not in registry:
        raise KeyError(f"unknown model {key!r}; known: {', '.join(sorted(registry))}")
    return registry[key]


def resolve_base(key: str, registry: dict[str, dict[str, Any]] | None = None) -> str:
    """The base key of an adapter key (`adapter_of`); any other key is returned as given, also a
    key the registry does not list (callers report unknown keys themselves)."""
    registry = load_registry() if registry is None else registry
    return (registry.get(key) or {}).get("adapter_of", key)


def is_adapter_key(key: str, registry: dict[str, dict[str, Any]] | None = None) -> bool:
    registry = load_registry() if registry is None else registry
    return "adapter_of" in (registry.get(key) or {})
