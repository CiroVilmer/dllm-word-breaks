"""How much of the M2 LoRA delta survives a bf16 merge (W + s*B@A rounded to bf16). CPU, no GPU.

Range-reads only the sampled base tensors from the pinned Hub `model.safetensors` (~230 MB per
layer, never the whole 7.7 GB file), loads the local fp32 adapter (`artifacts/ft-es/m2/ckpt-p100/`,
gitignored), and compares, per projection of the sampled layers:
- weight level: the retained delta eff = bf16(W + dW) - W against dW (relative error, cosine,
  share of entries whose delta vanished), and the median |dW| / |W|;
- output level, x ~ N(0, 1) rounded to bf16, 64 tokens (synthetic: real activations have
  outliers): each path's error against the exact fp64 (W + dW) x, for
    peft-fp32 (the current path): bf16( bf16(x W^T) + fp32(x A^T B^T) * s )
    peft-bf16 (adapter in bf16):  bf16( bf16(x W^T) + bf16(bf16(bf16(x A^T) B^T) * s) )
    merged-bf16:                  bf16( x bf16(W + dW)^T )
  as ||err|| / ||dW x|| (against the LoRA contribution) and ||err|| / ||(W + dW) x||.
Writes `data/merge_precision.csv`.

Usage (repo root): uv run python reports/experiment_3_ft_es/speed_options/merge_precision.py
    [--adapter DIR] [--layers 0,13,25]
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
from pathlib import Path

import torch
from huggingface_hub import HfFileSystem
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "data" / "merge_precision.csv"
REPO = "nvidia/Nemotron-Labs-Diffusion-3B"
REV = "0d51902da1f8869f83413ce642fab402fa5641e0"  # the registry's pinned revision
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


def bf(t: torch.Tensor) -> torch.Tensor:
    """Round to bf16 and back to fp32."""
    return t.to(torch.bfloat16).to(torch.float32)


def read_tensor(f, header: dict, base: int, name: str) -> torch.Tensor:
    meta = header[name]
    a, b = meta["data_offsets"]
    f.seek(base + a)
    raw = f.read(b - a)
    return torch.frombuffer(bytearray(raw), dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"])


def bf16_ulp(w: torch.Tensor) -> torch.Tensor:
    """Spacing of the bf16 grid at each (nonzero, normal) bf16 value: 2^(floor(log2|w|) - 7)."""
    _, e = torch.frexp(w)  # w = m * 2^e, 0.5 <= |m| < 1, so floor(log2|w|) = e - 1
    return torch.ldexp(torch.ones_like(w), e - 8)


def compare(W: torch.Tensor, A: torch.Tensor, B: torch.Tensor, s: float) -> dict:
    W, A, B = W.double(), A.double(), B.double()
    dW = s * (B @ A)
    merged = (W + dW).to(torch.bfloat16).double()
    eff = merged - W
    nz = W != 0
    in_ulps = (dW[nz].abs() / bf16_ulp(W[nz])).float()
    q = torch.quantile(
        in_ulps[torch.randperm(in_ulps.numel())[:1_000_000]], torch.tensor([0.1, 0.5, 0.9])
    )
    row = {
        # |dW| in units of the bf16 spacing of its own base weight (elementwise; zeros excluded)
        "dW_ulps_p10": q[0].item(),
        "dW_ulps_median": q[1].item(),
        "dW_ulps_p90": q[2].item(),
        "delta_rel_err": ((eff - dW).norm() / dW.norm()).item(),
        "delta_cos": torch.nn.functional.cosine_similarity(eff.flatten(), dW.flatten(), 0).item(),
        "delta_lost_share": ((eff == 0) & (dW != 0)).double().mean().item(),
    }
    x = torch.randn(64, W.shape[1], dtype=torch.float64).to(torch.bfloat16).double()
    exact = x @ (W + dW).T
    lora = x @ dW.T
    base_out = bf((x @ W.T).float())
    lora32 = ((x.float() @ A.float().T) @ B.float().T) * s
    lora16 = bf(bf(bf(x.float() @ bf(A.float()).T) @ bf(B.float()).T) * s)
    xa16 = bf(x.float() @ bf(A.float()).T)  # first GEMM, bf16 output
    paths = {
        "peft_fp32": bf(base_out + lora32).double(),
        "peft_bf16": bf(base_out + lora16).double(),
        # addmm_ into the bf16 base output: fp32 accumulation, one rounding at the end
        "fused_bf16": bf(base_out + xa16 @ bf(s * B.float()).T).double(),
        "merged_bf16": bf((x @ merged.T).float()).double(),
    }
    ref = paths["peft_fp32"]
    ref_err = (ref - exact).norm()
    for tag, y in paths.items():
        err = (y - exact).norm()
        row[f"{tag}_err_over_lora"] = (err / lora.norm()).item()
        row[f"{tag}_err_over_out"] = (err / exact.norm()).item()
        if tag != "peft_fp32":
            # replacement error: how far the candidate lands from the current path's output
            row[f"{tag}_vs_fp32_over_fp32_err"] = ((y - ref).norm() / ref_err).item()
            row[f"{tag}_vs_fp32_diff_share"] = (y != ref).double().mean().item()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, default=ROOT / "artifacts/ft-es/m2/ckpt-p100")
    ap.add_argument("--layers", default="0,13,25")
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    s = cfg["lora_alpha"] / cfg["r"]
    adapter = load_file(str(args.adapter / "adapter_model.safetensors"))
    rows = []
    with HfFileSystem().open(f"{REPO}@{REV}/model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        names = [k for k in header if k != "__metadata__"]
        for li in (int(v) for v in args.layers.split(",")):
            for p in PROJ:
                (wname,) = [k for k in names if f"layers.{li}." in k and k.endswith(f"{p}.weight")]
                (akey,) = [k for k in adapter if f"layers.{li}." in k and f".{p}.lora_A" in k]
                W = read_tensor(f, header, 8 + n, wname)
                row = {"layer": li, "proj": p, "base_dtype": header[wname]["dtype"]}
                row |= compare(W, adapter[akey], adapter[akey.replace("lora_A", "lora_B")], s)
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
