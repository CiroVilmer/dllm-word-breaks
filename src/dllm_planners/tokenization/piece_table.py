r"""Per-token flags for the masked-word rule R3 (OD-51), built once per tokenizer.

`PieceTable` holds five 1-D bool tensors, one entry per token id:

- `space_start`: the raw piece (`convert_ids_to_tokens`) starts with the byte-level space
  marker "Ġ".
- `first_is_letter`: the first non-space character of the decoded text is a letter.
- `last_is_letter`: the last character of the decoded text is a letter.
- `ends_newline`: the decoded text ends with a newline.
- `has_letter`: the decoded text contains at least one letter.

Length: `len(tokenizer)` by default. The model's logits can be wider than the tokenizer (Fast-dLLM
v2: config.vocab_size 151936 against len(tokenizer) 151666) and argmax runs over the full
width, so `from_tokenizer(tokenizer, vocab_size=N)` pads to N with all-False rows (no letter,
no space, no newline): a predicted id beyond the tokenizer is a no-word token.

Decoded text is `tokenizer.decode([id], clean_up_tokenization_spaces=False)`. "Letter" means
Unicode general category L* (the `\p{L}` of the output-side word definition), tested with
`unicodedata.category` (the `regex` module is not a dependency). A decoded text equal to U+FFFD
(a token that is only part of a multi-byte UTF-8 character) counts as a letter: documented
choice, so a split accented letter stays joined to its word.

DEVIATION from verbatim R3: every added token (`tokenizer.added_tokens_decoder`, which includes
the special tokens, the mask marker and `<|im_start|>`, `<tool_call>`, `<|fim_*|>`; the last
ones are missing from `all_special_ids`) has all flags False except `space_start`, which is
whatever the raw piece says. Reason: the output is cut at the stop token, and added tokens are
never `\p{L}+` words of the output; treating them as words would only shift the starts of the
shifted-boundary placebo. Not measured. Controller ruling of 2026-11-08, pending Ciro's sign-off
(vault note 2026-11-08-e3b-arms-pard-word-rule, "Adenda de implementación (2026-11-08)").

Newline test: the decision says "decoded text"; the 2026-11-08 measurement script used the raw
piece ending "Ċ". [medido: review of Task 2, 2026-11-08, all 151666 ids of the Fast-dLLM v2
tokenizer:
0 disagreements between piece.endswith("Ċ") and decode([i]).endswith("\n"); recorded in the vault
note 2026-11-08-e3b-arms-pard-word-rule, "Adenda de implementación (2026-11-08)"]. Condition 2 of
R3 (left neighbour does not end with a newline) is implied by condition 4 (left neighbour ends
with a letter), since a newline is not a letter; it is kept for fidelity to the decision.
Rule and evidence: `predicted_words.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from dllm_planners.tokenization.words import BYTE_LEVEL_SPACE, is_word_letter


@dataclass(frozen=True)
class PieceTable:
    space_start: torch.Tensor
    first_is_letter: torch.Tensor
    last_is_letter: torch.Tensor
    ends_newline: torch.Tensor
    has_letter: torch.Tensor

    @classmethod
    def from_tokenizer(cls, tokenizer, vocab_size: int | None = None) -> PieceTable:
        """One decode per token id: build once per tokenizer and reuse. `vocab_size` (the
        model's logit width) pads with all-False rows; it must be >= len(tokenizer)."""
        n = len(tokenizer)
        v = n if vocab_size is None else vocab_size
        if v < n:
            raise ValueError(f"vocab_size {v} is smaller than the tokenizer ({n})")
        added = set(getattr(tokenizer, "added_tokens_decoder", None) or ())
        space, first, last, newline, has = ([False] * v for _ in range(5))
        for i in range(n):
            piece = tokenizer.convert_ids_to_tokens(i)
            space[i] = bool(piece) and piece.startswith(BYTE_LEVEL_SPACE)
            if i in added:
                continue
            text = tokenizer.decode([i], clean_up_tokenization_spaces=False)
            stripped = text.lstrip(" ")
            newline[i] = text.endswith("\n")
            first[i] = bool(stripped) and is_word_letter(stripped[0])
            last[i] = bool(text) and is_word_letter(text[-1])
            has[i] = any(is_word_letter(c) for c in text)
        return cls(*(torch.tensor(x, dtype=torch.bool) for x in (space, first, last, newline, has)))

    def to(self, device) -> PieceTable:
        return PieceTable(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})
