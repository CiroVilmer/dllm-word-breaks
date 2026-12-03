"""Ad hoc S1 check (GPU): X4 `partial_block` of tests/gpu/test_ft_adapter_gpu.py in bf16 and fp32.

Reuses the test's own `x4_partial_block` with the random LoRA the S1 test run saved (r32, seed 0,
B std 0.02), loaded through the production `attach_adapter`. Records every per-(forward, row)
max |delta logit| instead of only the worst. If fp32 is near 0 while bf16 reaches ~2.6, the bf16
failure is kernel noise between the two cache-building paths; if fp32 stays large, it is a bug.
Run from the repo root: .venv/bin/python /tmp/s1_x4_fp32.py <adapter_dir> <out.json>
"""

import json
import statistics as st
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
import tests.gpu.test_ft_adapter_gpu as T  # noqa: E402

S = T.S
adapter_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
entry = T.get_entry(S.DLLM_KEY)
adapter = {
    "path": str(adapter_dir),
    "fingerprint": T.adapter_fingerprint(adapter_dir),
    "scope": T.ADAPTER_SCOPE,
}
pool, _sha = T.read_dataset(T.DATASET)
items = S.pick(pool, T.LANG, T.N_PROMPTS)

orig_max_delta = T.max_delta
results = {"adapter": adapter, "item_ids_first16": [i.id for i in items[: T.N_B1]]}


class Mini:
    pass


for name, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
    torch.cuda.reset_peak_memory_stats()
    model, tok = T.load_nemotron(entry, dtype, device="cuda")
    loaded = S.Loaded(
        model=model,
        tokenizer=tok,
        device=torch.device("cuda"),
        dtype=dtype,
        revision=entry["revision"],
        ar_stop_ids=(T.STOP_ID,),
        stub=False,
    )
    s = Mini()
    s.ids = [S.encode_item(loaded, i) for i in items]
    model = T.attach_adapter(model, adapter, root=adapter_dir.parent).eval()
    deltas: list[float] = []

    def recording(a, b, _d=deltas):
        d = orig_max_delta(a, b)
        _d.append(d)
        return d

    T.max_delta = recording
    try:
        res = T.x4_partial_block(s, model)
    except AssertionError as err:
        res = {"assertion": str(err)}
    T.max_delta = orig_max_delta
    srt = sorted(deltas)
    res["deltas_summary"] = (
        {
            "n": len(srt),
            "median": st.median(srt),
            "p90": srt[int(0.9 * (len(srt) - 1))],
            "max": srt[-1],
            "n_over_2_5": sum(d > 2.5 for d in srt),
            "n_over_1": sum(d > 1.0 for d in srt),
        }
        if srt
        else None
    )
    res["deltas"] = deltas
    res["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    results[name] = res
    print(name, json.dumps({k: v for k, v in res.items() if k != "deltas"}, default=str))
    del model, loaded, s
    T.release()

out_path.write_text(json.dumps(results, indent=1, default=str) + "\n", encoding="utf-8")
print("wrote", out_path)
