"""Fill the eight ft-es adapter fingerprints in configs/models.yaml and the preregistration §2.

    uv run python results/ft-es/launch/fill_fingerprints.py [--check]

The values come from the S3 chain log (results/ft-es/training/logs/s2s3-chain.txt, computed on
fs-l4 with models/nemotron_lora.py `adapter_fingerprint`) and are recomputed here from
artifacts/ft-es/ on this machine: any difference refuses the fill. Only the
`fingerprint: HUMAN-FILL` slot of each adapter key and the last cell of each §2 row change.
`--check` prints what would change and writes nothing. Run it after the extractor audit lets the
data freeze (Ciro, 2026-12-04).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHAIN_LOG = ROOT / "results/ft-es/training/logs/s2s3-chain.txt"
REGISTRY = ROOT / "configs/models.yaml"
PREREG = ROOT / "specs/ft_es_experiment/preregistration.md"
PLACEHOLDER = "HUMAN-FILL"


def key_of(path: str) -> str:
    """artifacts/ft-es/m1/ckpt-p25 -> nemotron-labs-diffusion-3b-ft-m1-p25 (p100 has no suffix)."""
    m = re.fullmatch(r"artifacts/ft-es/(m[12])/ckpt-p(25|50|75|100)", path)
    if not m:
        raise ValueError(f"unexpected adapter path {path!r}")
    arm, pct = m.groups()
    return f"nemotron-labs-diffusion-3b-ft-{arm}" + ("" if pct == "100" else f"-p{pct}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="print the changes, write nothing")
    args = ap.parse_args(argv)
    from dllm_planners.models.nemotron_lora import adapter_fingerprint

    logged = dict(
        re.findall(
            r"fingerprint (artifacts/ft-es/\S+) ([0-9a-f]{64})", CHAIN_LOG.read_text("utf-8")
        )
    )
    if len(logged) != 8:
        print(f"expected 8 fingerprints in {CHAIN_LOG}, found {len(logged)}", file=sys.stderr)
        return 1
    fps: dict[str, tuple[str, str]] = {}
    for path, fp in sorted(logged.items()):
        local = adapter_fingerprint(ROOT / path)
        if local != fp:
            print(f"{path}: local {local} != logged {fp}: refusing", file=sys.stderr)
            return 1
        fps[key_of(path)] = (path, fp)

    reg = REGISTRY.read_text("utf-8").splitlines(keepends=True)
    current = None
    n_reg = 0
    for i, line in enumerate(reg):
        m = re.match(r"^  (nemotron-labs-diffusion-3b-ft-\S+):\s*$", line)
        if m:
            current = m.group(1)
        elif current in fps and line.strip() == f"fingerprint: {PLACEHOLDER}":
            reg[i] = line.replace(PLACEHOLDER, fps[current][1])
            n_reg += 1
            print(f"models.yaml {current}: {fps[current][1]}")
    pre = PREREG.read_text("utf-8").splitlines(keepends=True)
    n_pre = 0
    for i, line in enumerate(pre):
        m = re.match(
            r"^\| `(nemotron-labs-diffusion-3b-ft-[^`]+)` \| `([^`]+)` \| HUMAN-FILL \|$",
            line.rstrip("\n"),
        )
        if m and m.group(1) in fps:
            if fps[m.group(1)][0] != m.group(2):
                print(
                    f"§2 row {m.group(1)}: path {m.group(2)} != {fps[m.group(1)][0]}",
                    file=sys.stderr,
                )
                return 1
            pre[i] = line.replace(f"| {PLACEHOLDER} |", f"| `{fps[m.group(1)][1]}` |")
            n_pre += 1
            print(f"preregistration §2 {m.group(1)}: {fps[m.group(1)][1]}")
    if n_reg != 8 or n_pre != 8:
        print(
            f"filled {n_reg} registry slots and {n_pre} §2 rows, expected 8 and 8", file=sys.stderr
        )
        return 1
    if args.check:
        print("check only: nothing written")
        return 0
    REGISTRY.write_text("".join(reg), encoding="utf-8", newline="\n")
    PREREG.write_text("".join(pre), encoding="utf-8", newline="\n")
    print("written: configs/models.yaml and specs/ft_es_experiment/preregistration.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
