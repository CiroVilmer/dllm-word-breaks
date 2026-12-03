"""Report the local environment and optionally run one forward pass of a registry model.

Usage:
    uv run python scripts/check_env.py
    uv run python scripts/check_env.py --forward fast-dllm-v2-1.5b
"""

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before transformers/huggingface_hub read HF_HOME

import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from dllm_planners.models.qwen3_mdlm import ignoring_remote_imports  # noqa: E402

PROMPT = "La capital de Argentina es"
NUM_MASKS = 8
BF16_MIN_COMPUTE_MAJOR = 8  # Ampere or newer; Turing (7.5) has no native bf16


def choose_dtype() -> torch.dtype:
    """bf16 where the GPU supports it natively, else fp16."""
    major, _minor = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= BF16_MIN_COMPUTE_MAJOR else torch.float16


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")


def snapshot_status(entry: dict) -> tuple[str, float]:
    """("present" | "no weights" | "MISSING", size in GiB) of the pinned snapshot in the local
    cache. A snapshot with config and tokenizer files only (the tokenizer-only fetches) is
    "no weights", not "present"."""
    try:
        path = Path(
            snapshot_download(entry["hf_id"], revision=entry["revision"], local_files_only=True)
        )
    except Exception:  # any failure means "not usable locally"
        return "MISSING", 0.0
    files = [f for f in path.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files) / 1024**3
    has_weights = any(f.name.endswith(WEIGHT_SUFFIXES) for f in files)
    return ("present" if has_weights else "no weights"), size


def is_downloaded(entry: dict) -> bool:
    return snapshot_status(entry)[0] == "present"


def report_environment(models: dict) -> None:
    print(f"OS: {platform.platform()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__} (CUDA build {torch.version.cuda})")
    print(f"transformers: {transformers.__version__}")
    print(f"HF_HOME: {os.environ.get('HF_HOME', '<unset, default cache>')}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}")
        print(f"VRAM: {props.total_memory / 1024**3:.1f} GiB")
        print(f"Compute capability: {props.major}.{props.minor}")
        dtype = choose_dtype()
        print(f"Chosen dtype: {dtype} (bf16 native: {props.major >= BF16_MIN_COMPUTE_MAJOR})")
    for model_id, entry in models.items():
        status, size = snapshot_status(entry)
        print(f"model {model_id}: snapshot {status} ({size:.2f} GiB)")


def forward_input_ids(entry: dict, prompt_ids: torch.Tensor) -> torch.Tensor:
    """The [1, n] ids of the check forward: prompt plus masks for a dLLM, the bare prompt for an
    autoregressive model (its registry `mask_token_id` is null: there is no mask to append)."""
    if entry["mask_token_id"] is None:
        if entry.get("paradigm") != "autoregressive":
            raise SystemExit("registry entry has no mask_token_id and is not autoregressive")
        return prompt_ids
    masks = torch.full((1, NUM_MASKS), entry["mask_token_id"], dtype=prompt_ids.dtype)
    return torch.cat([prompt_ids, masks], dim=1)


def run_forward(model_id: str, entry: dict) -> None:
    dtype = choose_dtype()
    kwargs = {"revision": entry["revision"], "trust_remote_code": entry["trust_remote_code"]}
    loader = getattr(transformers, entry["loader"])
    # Same scan filter as the adapters: qwen3-0.6b-mdlm's remote code imports `dllm` only in its
    # `__main__` block; models without that import load unchanged.
    with ignoring_remote_imports():
        tokenizer = transformers.AutoTokenizer.from_pretrained(entry["hf_id"], **kwargs)
        model = loader.from_pretrained(entry["hf_id"], dtype=dtype, **kwargs).to("cuda").eval()

    prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    input_ids = forward_input_ids(entry, prompt_ids).to("cuda")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"{model_id}: logits shape {tuple(logits.shape)}, dtype {logits.dtype}")
    print(f"finite logits: {bool(torch.isfinite(logits).all())}")
    print(
        f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB, time: {elapsed:.3f} s"
    )


def main() -> None:
    registry = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    # adapter keys (`adapter_of`) have no weights of their own: their base key covers them
    models = {k: e for k, e in registry["models"].items() if "adapter_of" not in e}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--forward", choices=sorted(models), help="run one forward on this model")
    args = parser.parse_args()
    report_environment(models)
    if args.forward:
        run_forward(args.forward, models[args.forward])


if __name__ == "__main__":
    main()
