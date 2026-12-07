"""PEFT LoRA adapters on Nemotron-Labs-Diffusion-3B, active only in bidirectional forwards.

An adapter is trained for the diffusion (bidirectional) forwards only, so it must never touch the
causal forwards: the prefill, the commit and the AR mode. `diffusion_mode` (models/nemotron.py)
calls `apply_adapter_mode` on every forward: when the model holds at least one PEFT LoRA layer and
no `adapter_forced_off` is active, the adapter is enabled iff the forward is bidirectional, and
the previous state is restored on exit. The toggle sets each LoRA layer's `_disable_adapters`
directly; PEFT's `enable_adapters` / `disable_adapter_layers` also flip `requires_grad`, which a
trainer must not see [sourced: peft 0.22.0 tuners/tuners_utils.py L2093-2110, read 2026-12-02].
A disabled LoRA layer runs only its base layer and never calls `lora_A` [sourced: peft 0.22.0
tuners/lora/layer.py L1182-1185]. Merged adapters are refused: disabling a merged layer makes
PEFT unmerge it inside the forward.

Identity: `adapter_fingerprint` is the sha256 over the `adapter_model.safetensors` bytes followed
by the canonical JSON (sorted keys, compact separators, UTF-8) of `adapter_config.json`, so a
change of the weights or of a config value such as `lora_alpha` changes it. The registry records
it; `attach_adapter` and `verify_adapter_entry` recompute it from the files and refuse a mismatch.
peft is imported lazily, so models without an adapter never import it.

Inference implementations (`set_lora_impl`, for the ft-es speed plan, vault note
10-research/investigations/2026-12-05-ft-es-speed-plan.md): `peft-fp32` (default) is PEFT's own
forward, with the fp32 adapter PEFT loads by default. `peft-bf16` is PEFT's own forward too (the
layer keeps PEFT's class, no override) with each layer's lora_A / lora_B weights cast in place to
the base weight's dtype (PEFT's `autocast_adapter_dtype=False` dtypes), so a timing difference
against `peft-fp32` is the dtype change only; the fp32 originals are kept aside as plain tensors
(not Parameters, not in the state_dict) and put back bit for bit by the next `set_lora_impl`.
`peft-bf16-emulated` (PEFT's op sequence in our own forward, bf16 adapter: it also removes PEFT's
Python dispatch; it is what the 2026-12-06 phase 1 run measured under the name `peft-bf16`
[measured: results/ft-es/speed/fwd-bench/manifest.json records the impl names only]),
`fused-bf16` and `merged-bf16` give each LoRA layer a cached subclass of PEFT's `lora.Linear`
whose forward is the same function computed from tensors derived in the base weight's dtype
("bf16" names the base dtype). The derived tensors always come from the fp32 originals, never from
bf16-cast parameters. Every implementation runs exactly `base_layer(x)` while the adapter is
disabled, so the causal forwards and `adapter_forced_off` are unchanged bit for bit. The
implementation is not part of `adapter_info` (the run manifest's adapter identity).
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from dllm_planners.models.registry import (
    ADAPTER_FIELDS,
    ADAPTER_SCOPE,
    ROOT,
    AdapterError,
    load_registry,
    resolve_base,
)

__all__ = [
    "ADAPTER_SCOPE",
    "LORA_IMPLS",
    "LORA_TARGETS",
    "AdapterError",
    "adapter_fingerprint",
    "adapter_forced_off",
    "adapter_info",
    "cache_lora_layers",
    "invalidate_lora_layers",
    "apply_adapter_mode",
    "attach_adapter",
    "lora_impl",
    "lora_layers",
    "requires_step",
    "resolve_base",
    "set_adapter_enabled",
    "set_lora_impl",
    "verify_adapter_entry",
]

WEIGHTS_NAME = "adapter_model.safetensors"
CONFIG_NAME = "adapter_config.json"
STEP_NAME = "step.json"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_FORCED_OFF_ATTR = "_dllm_adapter_forced_off"
_LAYERS_ATTR = "_dllm_lora_layers"


def import_peft() -> Any:
    """`import peft` without its FutureWarning about transformers < 5.6 (the repo pins 4.57.6)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Transformers < 5.6.*", category=FutureWarning)
        import peft
        import peft.tuners.lora  # noqa: F401
    return peft


def requires_step(key: str) -> bool:
    """Keys of the Spanish fine-tune experiment (`*-ft-*`) must ship a `step.json`."""
    return "-ft-" in key


def _bare(model: Any) -> Any:
    """The model under a PEFT wrapper (`PeftModel.get_base_model()`); any other model as given."""
    peft = sys.modules.get("peft")
    if peft is not None and isinstance(model, peft.PeftModel):
        return model.get_base_model()
    return model


def _walk_lora_layers(bare: Any) -> list[Any]:
    lora = sys.modules.get("peft.tuners.lora")
    if lora is None or not isinstance(bare, nn.Module):  # test stubs are not modules
        return []
    return [m for m in bare.modules() if isinstance(m, lora.LoraLayer)]


def cache_lora_layers(model: Any) -> list[Any]:
    """Walk the module tree once and keep the LoRA layer list on the bare model, so the per-forward
    `diffusion_mode` toggles do not walk every module (harness overhead that would show in the
    timing diagnostic of the adapter models only). `attach_adapter` calls it, and so does the
    trainer after `get_peft_model`. Call it again (or `invalidate_lora_layers`) after anything
    that changes the module tree (unload, merge, a second adapter)."""
    bare = _bare(model)
    layers = _walk_lora_layers(bare)
    if layers:
        object.__setattr__(bare, _LAYERS_ATTR, layers)
    return layers


def invalidate_lora_layers(model: Any) -> None:
    """Drop the cached layer list: `lora_layers` walks the tree again until the next cache."""
    bare = _bare(model)
    if _LAYERS_ATTR in getattr(bare, "__dict__", {}):
        object.__delattr__(bare, _LAYERS_ATTR)


def lora_layers(model: Any) -> list[Any]:
    """Every PEFT LoRA layer of the model (a PEFT wrapper or the bare model): the list cached by
    `cache_lora_layers` when present, else a walk of the module tree. Without peft imported no
    LoRA layer can exist, so a plain model costs no import and no module walk."""
    bare = _bare(model)
    cached = getattr(bare, "__dict__", {}).get(_LAYERS_ATTR)
    if cached is not None:
        return list(cached)
    return _walk_lora_layers(bare)


def _check_unmerged(layers: list[Any]) -> None:
    if any(layer.merged for layer in layers):
        raise AdapterError("a merged LoRA adapter cannot be toggled per forward; unmerge it")


def set_adapter_enabled(model: Any, enabled: bool) -> None:
    """Set `_disable_adapters = not enabled` on every LoRA layer (requires_grad untouched)."""
    layers = lora_layers(model)
    _check_unmerged(layers)
    for layer in layers:
        layer._disable_adapters = not enabled


def _forced_off(model: Any) -> bool:
    return getattr(_bare(model), _FORCED_OFF_ATTR, 0) > 0


@contextmanager
def adapter_forced_off(model: Any) -> Iterator[None]:
    """Disable the adapter for the body: `diffusion_mode` never enables it meanwhile. Nests; on
    exit the depth and every layer's previous state are restored, also when the body raises."""
    bare = _bare(model)
    layers = lora_layers(bare)
    _check_unmerged(layers)
    previous = [layer._disable_adapters for layer in layers]
    setattr(bare, _FORCED_OFF_ATTR, getattr(bare, _FORCED_OFF_ATTR, 0) + 1)
    for layer in layers:
        layer._disable_adapters = True
    try:
        yield
    finally:
        setattr(bare, _FORCED_OFF_ATTR, getattr(bare, _FORCED_OFF_ATTR) - 1)
        for layer, value in zip(layers, previous, strict=True):
            layer._disable_adapters = value


@contextmanager
def apply_adapter_mode(model: Any, bidirectional: bool) -> Iterator[None]:
    """The adapter part of `diffusion_mode`: enabled iff `bidirectional` (and not forced off),
    every layer's previous state restored on exit. No-op on a model without LoRA layers."""
    layers = lora_layers(model)
    if not layers:
        yield
        return
    _check_unmerged(layers)
    previous = [layer._disable_adapters for layer in layers]
    disabled = not bidirectional or _forced_off(model)
    for layer in layers:
        layer._disable_adapters = disabled
    try:
        yield
    finally:
        for layer, value in zip(layers, previous, strict=True):
            layer._disable_adapters = value


LORA_IMPLS = ("peft-fp32", "peft-bf16", "peft-bf16-emulated", "fused-bf16", "merged-bf16")
_IMPL_ATTR = "_dllm_lora_impl"
# Plain attributes on each LoRA layer (not Parameters or buffers: never in a state_dict, never
# touched by `.to()`): the derived tensors of the active implementation.
_DERIVED_ATTRS = (
    "_dllm_lora_a",
    "_dllm_lora_b",
    "_dllm_lora_sb",
    "_dllm_lora_w",
    "_dllm_lora_scaling",
)
# `peft-bf16` only: (adapter name, fp32 lora_A weight, fp32 lora_B weight), the tensors the layer's
# parameters held before the in-place cast. A plain attribute like the derived tensors.
_ORIGINALS_ATTR = "_dllm_lora_fp32"
_IMPL_CLASSES: dict[str, type] = {}  # impl -> cached subclass of peft's lora.Linear (lazy)


def lora_impl(model: Any) -> str:
    """The LoRA implementation `set_lora_impl` installed on the model; "peft-fp32" by default."""
    return getattr(_bare(model), _IMPL_ATTR, "peft-fp32")


def _single_adapter(layer: Any) -> str:
    """The one adapter name of a plain, unmerged LoRA Linear layer; AdapterError otherwise."""
    linear = import_peft().tuners.lora.Linear
    base = layer.get_base_layer()
    if (type(layer) is not linear and type(layer) not in _IMPL_CLASSES.values()) or (
        type(base) is not nn.Linear
    ):
        raise AdapterError(
            "set_lora_impl supports only peft's lora.Linear over a plain nn.Linear (no "
            f"subclass of either), got {type(layer).__name__} over {type(base).__name__}"
        )
    names = list(layer.lora_A.keys())
    if len(names) != 1 or list(layer.active_adapters) != names:
        raise AdapterError(
            f"set_lora_impl needs exactly one active adapter per layer, got {names} "
            f"(active {list(layer.active_adapters)})"
        )
    name = names[0]
    dropout = layer.lora_dropout[name]
    if (
        getattr(layer, "fan_in_fan_out", False)
        or name in getattr(layer, "lora_variant", {})
        or name in getattr(layer, "lora_magnitude_vector", {})
        or not (isinstance(dropout, nn.Identity) or getattr(dropout, "p", None) == 0)
    ):
        raise AdapterError(
            "set_lora_impl supports only plain LoRA on nn.Linear (no DoRA or other variant, no "
            "fan_in_fan_out, dropout 0)"
        )
    if getattr(layer, "lora_bias", {}).get(name) or layer.lora_B[name].bias is not None:
        raise AdapterError(
            "set_lora_impl does not support lora_bias=True (lora_B has a bias the variants would "
            "ignore)"
        )
    return name


@torch.no_grad()
def _restore_adapter_dtype(layer: Any) -> None:
    """Put the fp32 originals of a `peft-bf16` layer back into its lora_A / lora_B parameters
    (the same tensors, so bit for bit; moved to the parameter's current device if a `.to()` ran
    meanwhile). The Parameter objects are never replaced."""
    saved = layer.__dict__.pop(_ORIGINALS_ATTR, None)
    if saved is None:
        return
    name, a, b = saved
    for modules, original in ((layer.lora_A, a), (layer.lora_B, b)):
        if name in modules:
            weight = modules[name].weight
            weight.data = original.to(device=weight.device)


def _clear_impl(layer: Any) -> None:
    """Back to PEFT's class, forward and fp32 adapter weights, derived tensors dropped (no-op on a
    plain layer)."""
    if type(layer) in _IMPL_CLASSES.values():
        layer.__class__ = import_peft().tuners.lora.Linear
    _restore_adapter_dtype(layer)
    for attr in _DERIVED_ATTRS:
        layer.__dict__.pop(attr, None)


def _no_extra_args(args: tuple, kwargs: dict) -> None:
    if args or kwargs:
        raise TypeError("the LoRA impl overrides take only x when the adapter is enabled")


# The forwards below are methods of the per-impl subclasses (`_impl_class`): they read everything
# from `self`, so a deep copy of the model carries its own state (no closure over a layer, no
# reference cycle).


def _peft_bf16_emulated_forward(
    self: Any, x: torch.Tensor, *args: Any, **kwargs: Any
) -> torch.Tensor:
    base = self.base_layer
    if self._disable_adapters:
        return base(x, *args, **kwargs)
    _no_extra_args(args, kwargs)
    # PEFT's op sequence with the adapter in the base dtype: x is not cast.
    result = base(x)
    return result + F.linear(F.linear(x, self._dllm_lora_a), self._dllm_lora_b) * (
        self._dllm_lora_scaling
    )


def _fused_bf16_forward(self: Any, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    base = self.base_layer
    if self._disable_adapters:
        return base(x, *args, **kwargs)
    _no_extra_args(args, kwargs)
    out = base(x)  # a fresh tensor (bias included): safe to update in place
    if not out.is_contiguous():
        out = out.contiguous()
    x2 = x.reshape(-1, x.shape[-1])
    # out += (x A^T)(s B)^T in one addmm; s B was scaled in fp32, then cast.
    out.view(-1, out.shape[-1]).addmm_(x2 @ self._dllm_lora_a.T, self._dllm_lora_sb.T)
    return out


def _merged_bf16_forward(self: Any, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    base = self.base_layer
    if self._disable_adapters:
        return base(x, *args, **kwargs)
    _no_extra_args(args, kwargs)
    return F.linear(x, self._dllm_lora_w, base.bias)


_FORWARDS = {  # impls that override PEFT's forward (`peft-fp32` and `peft-bf16` do not)
    "peft-bf16-emulated": _peft_bf16_emulated_forward,
    "fused-bf16": _fused_bf16_forward,
    "merged-bf16": _merged_bf16_forward,
}


def _impl_class(impl: str) -> type:
    """The cached subclass of peft's `lora.Linear` whose forward is `impl`'s."""
    cls = _IMPL_CLASSES.get(impl)
    if cls is None:
        linear = import_peft().tuners.lora.Linear
        cls = type(
            f"{linear.__name__}_{impl.replace('-', '_')}",
            (linear,),
            {
                "forward": _FORWARDS[impl],
                "__module__": __name__,
                "__doc__": f"peft's lora.Linear with the `{impl}` forward (set_lora_impl).",
            },
        )
        _IMPL_CLASSES[impl] = cls
    return cls


@torch.no_grad()
def _derive(layer: Any, name: str, impl: str) -> dict[str, Any]:
    """The derived tensors of `impl`, each in the base weight's dtype (fresh storage, on the
    device of the tensor it is derived from; nothing is moved between devices). Always called on
    a layer in PEFT's state (`set_lora_impl` clears the previous impl first), so a and b are the
    fp32 originals; for `peft-bf16` the "derived" `_dllm_lora_a` / `_dllm_lora_b` are the bf16
    weights `_install_peft_bf16` puts into the parameters."""
    if _ORIGINALS_ATTR in layer.__dict__:
        raise RuntimeError("derive from the fp32 originals: clear the previous impl first")
    weight = layer.get_base_layer().weight
    scaling = layer.scaling[name]
    a = layer.lora_A[name].weight.detach()
    b = layer.lora_B[name].weight.detach()
    if impl == "peft-bf16":
        return {
            "_dllm_lora_a": a.to(weight.dtype, copy=True),
            "_dllm_lora_b": b.to(weight.dtype, copy=True),
        }
    if impl == "peft-bf16-emulated":
        return {
            "_dllm_lora_a": a.to(weight.dtype, copy=True),
            "_dllm_lora_b": b.to(weight.dtype, copy=True),
            "_dllm_lora_scaling": scaling,
        }
    if impl == "fused-bf16":
        return {
            "_dllm_lora_a": a.to(weight.dtype, copy=True),
            "_dllm_lora_sb": (scaling * b.float()).to(weight.dtype),
        }
    # W' = W + s B A in fp32 (one fp32 temporary besides the three operands), then cast
    merged = torch.addmm(weight.detach().float(), b.float(), a.float(), alpha=scaling)
    return {"_dllm_lora_w": merged.to(weight.dtype)}


@torch.no_grad()
def _install_peft_bf16(layer: Any, name: str, derived: dict[str, Any]) -> None:
    """Swap the layer's lora_A / lora_B weights for the bf16 `derived` tensors, in place (`.data`:
    the Parameter objects and PEFT's class stay), keeping the fp32 tensors in `_ORIGINALS_ATTR`."""
    a_param = layer.lora_A[name].weight
    b_param = layer.lora_B[name].weight
    layer.__dict__[_ORIGINALS_ATTR] = (name, a_param.data, b_param.data)
    a_param.data = derived["_dllm_lora_a"]
    b_param.data = derived["_dllm_lora_b"]


def set_lora_impl(model: Any, impl: str) -> None:
    """Switch every LoRA layer of the model (bare or PEFT wrapper) to `impl` (see LORA_IMPLS);
    reversible; `peft-fp32` restores the adapter weights bit for bit.

    - `peft-fp32`: PEFT's own forward and fp32 adapter (each layer gets its class and its fp32
      weights back, derived tensors dropped).
    - `peft-bf16`: PEFT's own forward (class untouched) with lora_A / lora_B cast in place to the
      base dtype; the fp32 originals are kept aside. While active, the adapter parameters (and so
      the state_dict) hold bf16 values: switch back before saving or training.
    - `peft-bf16-emulated`: `base(x) + B(A(x)) * scaling` in our own forward with A, B cast to the
      base dtype (derived copies, PEFT's parameters untouched), x not cast: PEFT's op sequence
      without PEFT's Python dispatch.
    - `fused-bf16`: `out = base(x)`, then `out += (x A^T) (s B)^T` with one in-place addmm on the
      2-D view; `s B` is computed in fp32, then cast to the base dtype.
    - `merged-bf16`: `F.linear(x, W', bias)` with `W' = (W + s B A)` computed in fp32 once at
      switch time and cast to the base dtype (one extra copy of every adapted weight in memory).

    The impls with their own forward change each layer's `__class__` to a cached subclass of peft's
    `lora.Linear` whose forward reads `self` (no closure, no reference cycle: a deleted model frees
    its weights without a gc pass, and a `copy.deepcopy` of a switched model is self-contained).

    With `_disable_adapters` set (causal forwards, `adapter_forced_off`, outside `diffusion_mode`)
    every implementation runs `base_layer(x)` only. The derived tensors are taken from the current
    weights, dtype and device: after a `.to()` or a weight change, call this again. Refuses an
    unknown impl (ValueError); for the other impls also a model without LoRA layers, PEFT-merged
    layers, and layers that are not exactly peft's `lora.Linear` over exactly `nn.Linear` with a
    single plain adapter (no DoRA, `lora_bias`, dropout or fan_in_fan_out) (AdapterError). All
    checks run before any layer is touched, so a refused call keeps the previous impl.
    If deriving fails midway (e.g. out of memory), every layer is back on `peft-fp32` and the
    error is re-raised. `peft-fp32` never refuses a model it can restore."""
    if impl not in LORA_IMPLS:
        raise ValueError(f"unknown LoRA impl {impl!r}; expected one of {LORA_IMPLS}")
    layers = lora_layers(model)
    if impl != "peft-fp32":
        if not layers:
            raise AdapterError(f"LoRA impl {impl!r} needs a model with LoRA layers")
        _check_unmerged(layers)
        names = [_single_adapter(layer) for layer in layers]  # validate all before touching any
    for layer in layers:  # drop the previous impl first: two merged copies never coexist
        _clear_impl(layer)
    bare = _bare(model)
    getattr(bare, "__dict__", {}).pop(_IMPL_ATTR, None)
    if impl == "peft-fp32":
        return
    try:
        cls = None if impl == "peft-bf16" else _impl_class(impl)
        for layer, name in zip(layers, names, strict=True):
            derived = _derive(layer, name, impl)
            if cls is None:
                _install_peft_bf16(layer, name, derived)
                continue
            for attr, value in derived.items():
                object.__setattr__(layer, attr, value)
            layer.__class__ = cls
    except BaseException:  # e.g. out of memory midway: back to PEFT everywhere, not mixed
        for layer in layers:
            _clear_impl(layer)
        raise
    object.__setattr__(bare, _IMPL_ATTR, impl)


def adapter_info(model: Any) -> dict[str, Any] | None:
    """`{path, fingerprint, scope, step}` of the adapter `attach_adapter` loaded, else None."""
    info = getattr(_bare(model), "_dllm_adapter", None)
    return dict(info) if info is not None else None


def _canonical_json(path: Path) -> bytes:
    data = json.loads(path.read_text(encoding="utf-8"))
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def adapter_fingerprint(adapter_dir: Path) -> str:
    """sha256 hex over the safetensors bytes, then the canonical JSON of the adapter config."""
    adapter_dir = Path(adapter_dir)
    digest = hashlib.sha256()
    with (adapter_dir / WEIGHTS_NAME).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    digest.update(_canonical_json(adapter_dir / CONFIG_NAME))
    return digest.hexdigest()


def _tensor_names(weights: Path) -> list[str]:
    """Tensor names from the safetensors header (8-byte little-endian length, then JSON)."""
    with weights.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    return [name for name in header if name != "__metadata__"]


def _check_lora_only(adapter_dir: Path) -> None:
    """Refuse anything but plain LoRA matrices: saved embeddings or `modules_to_save` would
    replace base weights that the causal forwards use too, outside the bidirectional scope."""
    config = json.loads((adapter_dir / CONFIG_NAME).read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or config.get("modules_to_save"):
        raise AdapterError(
            f"{adapter_dir}: only plain LoRA adapters are allowed (peft_type "
            f"{config.get('peft_type')!r}, modules_to_save {config.get('modules_to_save')!r})"
        )
    other = [
        n
        for n in _tensor_names(adapter_dir / WEIGHTS_NAME)
        if ".lora_A." not in n and ".lora_B." not in n
    ]
    if other:
        raise AdapterError(
            f"{adapter_dir}: tensors other than lora_A / lora_B ({', '.join(other[:3])}): they "
            "would change the causal forwards too"
        )


def _adapter_dir(adapter: Mapping[str, Any] | None, root: Path, *, require_step: bool) -> Path:
    """Check the registry block and the files; return the adapter directory."""
    if not isinstance(adapter, Mapping) or any(not adapter.get(f) for f in ADAPTER_FIELDS):
        raise AdapterError(f"incomplete adapter block {adapter!r}: needs {list(ADAPTER_FIELDS)}")
    if adapter["scope"] != ADAPTER_SCOPE:
        raise AdapterError(f"adapter scope must be {ADAPTER_SCOPE!r}, got {adapter['scope']!r}")
    path = Path(adapter["path"])
    adapter_dir = path if path.is_absolute() else Path(root) / path
    if not adapter_dir.is_dir():
        raise AdapterError(f"adapter directory {adapter_dir} does not exist")
    names = (WEIGHTS_NAME, CONFIG_NAME) + ((STEP_NAME,) if require_step else ())
    missing = [n for n in names if not (adapter_dir / n).is_file()]
    if missing:
        raise AdapterError(f"adapter directory {adapter_dir} lacks {', '.join(missing)}")
    found = adapter_fingerprint(adapter_dir)
    if found != adapter["fingerprint"]:
        raise AdapterError(
            f"adapter fingerprint mismatch in {adapter_dir}: the files hash to {found}, the "
            f"registry says {adapter['fingerprint']}"
        )
    _check_lora_only(adapter_dir)
    return adapter_dir


def _read_step(adapter_dir: Path) -> int | None:
    """The integer `step` of `step.json` (the trainer writes {step, horizon, arm, ...}; only
    `step` is recorded), or None without the file."""
    path = adapter_dir / STEP_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("step"), int):
        raise AdapterError(f"{path} must be a JSON object with an integer `step`")
    return data["step"]


def attach_adapter(
    model: Any, adapter: Mapping[str, Any] | None, *, root: Path, require_step: bool = False
) -> Any:
    """Load the registry's adapter onto `model` and return the bare model with the LoRA layers
    injected (`PeftModel.from_pretrained(...).get_base_model()`). Fails closed (AdapterError) on
    an incomplete block, a scope other than bidirectional, a missing directory or file (with
    `require_step`, also `step.json`), a `step.json` without an integer `step`, a fingerprint
    mismatch, or saved tensor keys that do not match the model's LoRA layers one to one (PEFT's
    `strict_adapter_check="error"`; its default only warns and leaves the layers at their init
    weights [sourced: peft 0.22.0 peft_model.py L493, L1687-1706, read 2026-12-02]). On a key
    mismatch `model` may already hold injected layers: discard it. Sets `model._dllm_adapter`,
    caches the LoRA layer list and leaves the adapter disabled (see `apply_adapter_mode`)."""
    adapter_dir = _adapter_dir(adapter, Path(root), require_step=require_step)
    step = _read_step(adapter_dir)
    peft = import_peft()
    try:
        wrapper = peft.PeftModel.from_pretrained(
            model, str(adapter_dir), is_trainable=False, strict_adapter_check="error"
        )
    except RuntimeError as err:
        raise AdapterError(f"adapter {adapter_dir} does not fit the model: {err}") from err
    bare = wrapper.get_base_model()
    bare._dllm_adapter = {
        "path": str(adapter["path"]),
        "fingerprint": adapter["fingerprint"],
        "scope": adapter["scope"],
        "step": step,
    }
    cache_lora_layers(bare)
    # Off outside `diffusion_mode`: an unwrapped forward (causal, AR, a plain call) runs M0;
    # `apply_adapter_mode` enables the adapter only inside the bidirectional forwards.
    set_adapter_enabled(bare, False)
    return bare


def verify_adapter_entry(
    key: str, *, root: Path = ROOT, registry: dict[str, dict[str, Any]] | None = None
) -> None:
    """Recompute the on-disk fingerprint of an adapter key and compare it with the registry, so
    files changed under an unchanged registry entry are refused. No-op for other keys."""
    registry = load_registry() if registry is None else registry
    entry = registry.get(key) or {}
    if "adapter_of" not in entry:
        return
    try:
        adapter_dir = _adapter_dir(
            entry.get("adapter"), Path(root), require_step=requires_step(key)
        )
        _read_step(adapter_dir)
    except AdapterError as err:
        raise AdapterError(f"{key}: {err}") from err
