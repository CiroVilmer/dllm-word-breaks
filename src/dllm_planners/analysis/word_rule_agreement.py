r"""Agreement of the masked-word rule R3 (OD-51) with the final output's words, under the
prediction noise of real decode traces. CPU only: reads run directories and a tokenizer (to
build the `PieceTable` and decode the output), never model weights.

Why: the oracle-case agreement of R3 with the `\p{L}+` segmentation (final tokens, no masks) is
documented, with its caveats, in `tokenization/predicted_words.py`; the arms use R3 on PREDICTED
tokens next to still-masked positions. How often that changes the word relation between a
step's candidates is untested [hypothesis]; this tool is meant to measure it on stored traces
(planned: the pilot traces, checkpoint 0 of the E3b plan). It has not been run on any real trace
yet: nothing in this module is a result, and the tests only check the arithmetic on hand-built
traces.

Reconstruction, per sample (`steps.jsonl` in file order, positions absolute):

- Canvas before row s: `prompt_ids` at 0..P-1; every position revealed by an EARLIER row (its
  `chosen` / `tok`, decode rows and the forced reveals of prefill and commit rows alike) holds
  that token; every other position is `manifest.model.mask_id`. Its length covers the output and
  every position the steps name.
- At a decode row with candidates (`cand`), each candidate's predicted token is its top-1,
  `top_ids[j][0]`: the argmax the StepView builder writes in before computing R3 (`tok` exists only
  for the chosen positions, so it is not used for the prediction; how often a chosen `tok` differs
  from its top-1 is counted as `chosen_tok_differs_from_top1`, e.g. ties or sampling). The
  predictions are written into a copy of the canvas and `word_ids` gives the R3 word id
  (absolute position of the word's first token, or NO_WORD) of every candidate. A row whose
  candidates lack a top-1 (`topk` 0) is skipped and counted (`steps_skipped_no_top1`).
- Truth: `WordMap.from_token_ids(..., scheme="letters")` on the final `output_ids` (generated
  ids, at absolute position P + i), with the tokenizer's added tokens
  (`trace.pieces.added_token_ids`, the stop token among them) left out as no-word, the same
  deviation as `PieceTable`. A candidate's true word id is the absolute position of the first
  token of its `\p{L}+` word, or NO_WORD when it is outside any word. A candidate at or past the
  end of the output (after the stop cut) has no truth: it is counted (`candidates_past_output`)
  and left out of every pair.

Metrics, per language (pooled over runs and samples):

- `token_agreement`: share of evaluated candidates whose R3 word id equals the true word id
  (both NO_WORD counts as agreement). Stricter than the pair relation: the R3 walk stops at a
  masked left neighbour, so a word whose first token is still masked gets a later start.
- Pairs: every unordered pair of evaluated candidates of the same decode row. Same word means
  equal ids AND not NO_WORD (two no-word candidates are not one word; this is how one-per-word
  builds its conflicts, `decoding/planners/grouping.py`). `pair_agreement` = share of pairs where
  R3's same-word relation equals the truth's; `wrong_join` = R3 same, truth different;
  `wrong_split` = R3 different, truth same; the rates are over `pairs`.
- `share_steps_conflict_changed`: over decode rows with at least two evaluated candidates
  (`steps_multi`), the share with at least one disagreeing pair, i.e. rows where an R3 error
  changes one-per-word's conflict set (restricted to the evaluated candidates).
- `top1_differs_from_final`: evaluated candidates whose top-1 is not the final token (the amount
  of prediction noise the agreement was measured under).

Language: the run manifest's `dataset.name` names `<datasets_dir>/<name>.jsonl`; a sample id
found there takes that item's `lang`. Otherwise the `-(es|en)-` part of the sample id; otherwise
"unknown".
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from dllm_planners.analysis.ar_gate import LANG_PATTERN
from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.tokenization.predicted_words import word_ids
from dllm_planners.tokenization.words import NO_WORD, WordMap
from dllm_planners.trace.io import read_manifest, read_result, read_steps
from dllm_planners.trace.pieces import added_token_ids

UNKNOWN = "unknown"

COUNTS = (
    "samples",
    "steps",
    "steps_skipped_no_top1",
    "steps_multi",
    "steps_conflict_changed",
    "candidates",
    "candidates_past_output",
    "token_agree",
    "pairs",
    "pair_agree",
    "wrong_join",
    "wrong_split",
    "top1_differs_from_final",
    "chosen_tok_differs_from_top1",
)
RATES = {
    "token_agreement": ("token_agree", "candidates"),
    "pair_agreement": ("pair_agree", "pairs"),
    "wrong_join_rate": ("wrong_join", "pairs"),
    "wrong_split_rate": ("wrong_split", "pairs"),
    "share_steps_conflict_changed": ("steps_conflict_changed", "steps_multi"),
}


def _dataset_langs(datasets_dir: Path | None, name: str) -> dict[str, str]:
    if datasets_dir is None:
        return {}
    path = Path(datasets_dir) / f"{name}.jsonl"
    if not path.is_file():
        return {}
    langs: dict[str, str] = {}
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            if "id" in item and item.get("lang"):
                langs[str(item["id"])] = str(item["lang"])
    return langs


def language_of(sample_id: str, langs: Mapping[str, str]) -> str:
    """The dataset item's `lang`, else the `-es-` / `-en-` part of the id, else "unknown"."""
    if sample_id in langs:
        return langs[sample_id]
    match = LANG_PATTERN.search(sample_id)
    return match.group(1) if match else UNKNOWN


def true_word_starts(
    tokenizer: Any, output_ids: Sequence[int], prompt_len: int, special_ids: Iterable[int]
) -> list[int]:
    """Per output token: absolute position of the first token of its `\\p{L}+` word, or
    NO_WORD."""
    words = WordMap.from_token_ids(
        lambda sub: tokenizer.decode(sub, clean_up_tokenization_spaces=False),
        list(output_ids),
        frozenset(special_ids),
        scheme="letters",
    )
    first: dict[int, int] = {}
    starts = []
    for i, word in enumerate(words.word_id):
        if word == NO_WORD:
            starts.append(NO_WORD)
            continue
        first.setdefault(word, prompt_len + i)
        starts.append(first[word])
    return starts


def _same(a: int, b: int) -> bool:
    return a == b and a != NO_WORD


def _sample_counts(
    manifest: Mapping[str, Any],
    result: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    table: PieceTable,
    tokenizer: Any,
    special_ids: frozenset[int],
) -> dict[str, int]:
    counts = dict.fromkeys(COUNTS, 0)
    counts["samples"] = 1
    mask_id = int(manifest["model"]["mask_id"])
    prompt = [int(i) for i in result["prompt_ids"]]
    out = [int(i) for i in result["output_ids"]]
    p = len(prompt)
    for i, token in enumerate(result.get("tokens", [])):
        if token["pos"] != p + i:
            raise ValueError(
                f"{result['sample_id']}: token {i} is at position {token['pos']}, expected {p + i}"
            )
    truth = true_word_starts(tokenizer, out, p, special_ids)
    end = p + len(out)
    named = [int(x) for row in steps for x in (*row["cand"], *row["chosen"])]
    length = max([end, *(x + 1 for x in named)])
    canvas = torch.full((length,), mask_id, dtype=torch.int64)
    if p:
        canvas[:p] = torch.tensor(prompt, dtype=torch.int64)

    for row in steps:
        cand = [int(x) for x in row["cand"]]
        if row["role"] == "decode" and cand:
            _decode_row(row, cand, canvas, table, mask_id, truth, out, p, end, counts)
        for pos, tok in zip(row["chosen"], row["tok"], strict=True):
            canvas[int(pos)] = int(tok)
    return counts


def _decode_row(row, cand, canvas, table, mask_id, truth, out, p, end, counts) -> None:
    top_ids = row["top_ids"]
    if len(top_ids) != len(cand) or any(len(t) == 0 for t in top_ids):
        counts["steps_skipped_no_top1"] += 1
        return
    top1 = [int(t[0]) for t in top_ids]
    index_of = {pos: j for j, pos in enumerate(cand)}
    for pos, tok in zip(row["chosen"], row["tok"], strict=True):
        j = index_of.get(int(pos))
        if j is not None and int(tok) != top1[j]:
            counts["chosen_tok_differs_from_top1"] += 1
    counts["steps"] += 1
    filled = canvas.clone()
    positions = torch.tensor(cand, dtype=torch.int64)
    filled[positions] = torch.tensor(top1, dtype=torch.int64)
    r3 = word_ids(filled, positions, table, mask_id=mask_id).tolist()

    evaluated: list[tuple[int, int]] = []  # (R3 id, true id)
    for j, pos in enumerate(cand):
        if not p <= pos < end:
            counts["candidates_past_output"] += 1
            continue
        counts["candidates"] += 1
        true = truth[pos - p]
        counts["token_agree"] += int(r3[j] == true)
        counts["top1_differs_from_final"] += int(top1[j] != out[pos - p])
        evaluated.append((r3[j], true))

    if len(evaluated) < 2:
        return
    counts["steps_multi"] += 1
    changed = False
    for a in range(len(evaluated)):
        for b in range(a + 1, len(evaluated)):
            r3_same = _same(evaluated[a][0], evaluated[b][0])
            true_same = _same(evaluated[a][1], evaluated[b][1])
            counts["pairs"] += 1
            if r3_same == true_same:
                counts["pair_agree"] += 1
            elif r3_same:
                counts["wrong_join"] += 1
                changed = True
            else:
                counts["wrong_split"] += 1
                changed = True
    counts["steps_conflict_changed"] += int(changed)


def _with_rates(counts: Mapping[str, int]) -> dict[str, Any]:
    out: dict[str, Any] = dict(counts)
    for name, (num, den) in RATES.items():
        out[name] = counts[num] / counts[den] if counts[den] else None
    return out


def sample_dirs(run_dir: Path) -> list[Path]:
    root = Path(run_dir) / "samples"
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir() if (d / "result.json").is_file())


def word_rule_agreement(
    run_dirs: Iterable[Path],
    piece_table: PieceTable,
    tokenizer: Any,
    *,
    datasets_dir: Path | None = None,
) -> dict[str, Any]:
    """Pooled R3 agreement per language over every sample of `run_dirs` (module docstring).

    `piece_table` is built from `tokenizer` (padded to the model's logit width); `tokenizer` also
    decodes the final output for the truth and supplies the added-token ids. All runs must share
    that tokenizer."""
    by_lang: dict[str, dict[str, int]] = {}
    runs: list[str] = []
    special = added_token_ids(tokenizer)
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        manifest = read_manifest(run_dir)
        runs.append(str(manifest.get("run_id", run_dir.name)))
        langs = _dataset_langs(datasets_dir, str(manifest["dataset"]["name"]))
        for sample_dir in sample_dirs(run_dir):
            result = read_result(sample_dir)
            counts = _sample_counts(
                manifest, result, read_steps(sample_dir), piece_table, tokenizer, special
            )
            lang = language_of(str(result["sample_id"]), langs)
            total = by_lang.setdefault(lang, dict.fromkeys(COUNTS, 0))
            for key, value in counts.items():
                total[key] += value
    return {
        "runs": runs,
        "by_language": {lang: _with_rates(c) for lang, c in sorted(by_lang.items())},
        "notes": (
            "R3 agreement with the final output's \\p{L}+ words under prediction noise; "
            "definitions in dllm_planners.analysis.word_rule_agreement. Not reviewed by a human."
        ),
    }
