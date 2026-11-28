"""Ad hoc check (lead, 2026-11-28): do the two bf16 diffusion-vs-generate divergences of the smoke's
parity section (mgsm-en-0004 at token 299, mgsm-en-0009 at token 44) disappear in fp32?
Our loop (NemotronAdapter + NativeThreshold tau 0.9, 512 new tokens) vs the remote generate, both in
bf16 and in fp32 (in-place cast via analysis.nemotron_smoke.full_precision, TF32 off).
Two identical-in-bf16 items are included as controls. Writes one JSON to argv[1]."""

import json
import sys
from pathlib import Path

import torch

from dllm_planners.analysis import nemotron_smoke as S
from dllm_planners.models.nemotron import BLOCK, STOP_ID, diffusion_mode

ITEMS = ["mgsm-en-0004", "mgsm-en-0009", "mgsm-en-0000", "mgsm-es-0000"]
MAX_NEW = 512


def run(loaded, dec, ids):
    model = loaded.model
    n = len(ids)
    res = dec.loop("native", ids)
    gen = S.until_stop(list(res.output_ids[n:]), (STOP_ID,))
    prompt = torch.tensor([ids], dtype=torch.long, device=loaded.device)
    with torch.no_grad(), diffusion_mode(model, on=True):
        out, nfe = model.generate(prompt, MAX_NEW, BLOCK, threshold=S.TAU, eos_token_id=STOP_ID)
    official = S.until_stop(out[0].tolist()[n:], (STOP_ID,))
    return {**S.compare(official, gen), "nfe_official": int(nfe)}


def main() -> None:
    out_path = Path(sys.argv[1])
    S.seed_all(0)
    cfg = S.SmokeConfig(out_dir=out_path.parent, datasets_dir=Path("datasets"))
    pools, _ = S.load_pools(cfg)
    by_id = {it.id: it for it in pools["mgsm"]}
    loaded = S.load_real()
    dec = S.Decoder(loaded, MAX_NEW)
    result = {"items": ITEMS, "max_new_tokens": MAX_NEW, "tau": S.TAU, "bf16": {}, "fp32": {}}
    for item_id in ITEMS:
        ids = S.encode_item(loaded, by_id[item_id])
        result["bf16"][item_id] = run(loaded, dec, ids)
        print("bf16", item_id, result["bf16"][item_id], flush=True)
    with S.full_precision(loaded.model) as flags:
        result["fp32_flags"] = flags
        for item_id in ITEMS:
            ids = S.encode_item(loaded, by_id[item_id])
            result["fp32"][item_id] = run(loaded, dec, ids)
            print("fp32", item_id, result["fp32"][item_id], flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
