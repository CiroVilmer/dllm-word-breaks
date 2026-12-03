"""Download model weights from the Hugging Face Hub into HF_HOME (no model is loaded).

Usage: uv run python scripts/download_models.py fast-dllm-v2-1.5b qwen3-0.6b-mdlm
"""

import argparse
import os
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # must run before huggingface_hub reads HF_HOME

import huggingface_hub.file_download as hf_file_download  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError  # noqa: E402

GATED_HINT = (
    "gated model: open https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct, "
    "request access, then set HF_TOKEN in .env"
)

if os.name == "nt":
    # Creating symlinks on Windows needs admin rights or Developer Mode, and huggingface_hub
    # 0.36 crashes (WinError 1314) instead of falling back. Store plain files instead; the
    # cache layout stays valid for transformers.
    hf_file_download.are_symlinks_supported = lambda *_args, **_kwargs: False


def dir_size_gb(path: str) -> float:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9


def _gated_exit(model_id: str) -> int:
    print(f"{model_id}: {GATED_HINT}", file=sys.stderr)
    return 1


def main() -> None:
    registry = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
    # adapter keys (`adapter_of`) have no weights of their own: their base key covers them
    models = {k: e for k, e in registry["models"].items() if "adapter_of" not in e}
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model_ids", nargs="+", choices=sorted(models))
    for model_id in parser.parse_args().model_ids:
        entry = models[model_id]
        try:
            path = snapshot_download(repo_id=entry["hf_id"], revision=entry["revision"])
        except GatedRepoError:
            sys.exit(_gated_exit(model_id))
        except HfHubHTTPError as err:
            if getattr(err.response, "status_code", None) not in (401, 403):
                raise
            sys.exit(_gated_exit(model_id))
        print(f"{model_id}: {path} ({dir_size_gb(path):.2f} GB)")


if __name__ == "__main__":
    main()
