r"""The word of a masked candidate: rule R3 applied to predicted tokens (OD-51).

Decided by Ciro, 2026-11-08. A position joins the word of its left neighbour iff all four hold:

1. its token's raw piece does not start with "Ġ";
2. the left neighbour's decoded text does not end with a newline;
3. its decoded text's first non-space character is a letter;
4. the left neighbour's decoded text ends with a letter.

A position whose decoded text has no letter belongs to no word (`NO_WORD`). Letter means Unicode
category L*, the same `\p{L}+` word as the output-side definition. A decoded text equal to
U+FFFD (partial UTF-8) counts as a letter; this choice is documented, not measured.

`word_ids` returns, for each queried position, the absolute position of the first token of its
word, found by walking left through the canvas while the join condition holds. The walk can go
into the prompt and stops at position 0 or at a `mask_id` (a still-masked left neighbour carries
no prediction). A
position that itself holds `mask_id` gets `NO_WORD`. A token id >= `len(table)` raises
ValueError (build the table with `vocab_size` = the logit width). Added tokens are no-word by a
documented deviation (see `piece_table.py`).

Evidence on the oracle case [medido: the OD-51 section of
vault/10-research/investigations/2026-11-08-e3b-arms-pard-word-rule.md; Fast-dLLM v2
tokenizer, pinned revision, no weights; 300 prompts per language, 150 MGSM + 150 IFEval, seed 0]:
per-token agreement of R3 with the `\p{L}+` segmentation is 100 % in Spanish and 100 % in English
(R1 84.9 % / 78.1 %, R2 99.9 % / 98.3 %). Caveats: R3 and the truth are both letter-run rules, so
the 100 % is partly circular (it shows only that the rule is expressible from decoded text);
the samples are prompts, not generations; the English sample is biased by the MGSM scaffold.

[hypothesis] The rule is untested under prediction noise (a candidate's argmax is not its final
token, or its left neighbour is also a prediction). Task 9 of the E3b plan measures that.

The tests agree with a letter-run oracle on a fake tokenizer
(`tests/unit/test_predicted_words.py`); that is a check of the implementation, not new evidence.
"""

from __future__ import annotations

import torch

from dllm_planners.tokenization.piece_table import PieceTable
from dllm_planners.tokenization.words import NO_WORD


def word_ids(
    tokens: torch.Tensor, positions: torch.Tensor, table: PieceTable, *, mask_id: int
) -> torch.Tensor:
    """R3 word id (absolute position of the word's first token, or NO_WORD) per position.

    `tokens` is the row canvas of length L with the candidates' predicted tokens already written
    in place of masks; the caller passes a copy. `positions` is a 1-D index tensor. Returns int64
    of the same length as `positions`.
    """
    length = tokens.shape[0]
    size = table.has_letter.shape[0]
    if length and (int(tokens.max()) >= size or int(tokens.min()) < 0):
        raise ValueError(f"token id out of range for a piece table of {size} rows")
    is_mask = tokens == mask_id

    if length == 0 or positions.numel() == 0:
        return torch.empty(positions.shape, dtype=torch.int64, device=tokens.device)
    join = torch.zeros(length, dtype=torch.bool, device=tokens.device)
    if length > 1:
        cur, left = tokens[1:], tokens[:-1]
        join[1:] = (
            ~table.space_start[cur]
            & ~table.ends_newline[left]
            & table.first_is_letter[cur]
            & table.last_is_letter[left]
            & ~is_mask[1:]
            & ~is_mask[:-1]
        )
    index = torch.arange(length, device=tokens.device)
    start = torch.cummax(torch.where(join, torch.zeros_like(index), index), dim=0).values
    out = torch.where(
        table.has_letter[tokens[positions]] & ~is_mask[positions], start[positions], NO_WORD
    )
    return out.to(torch.int64)
