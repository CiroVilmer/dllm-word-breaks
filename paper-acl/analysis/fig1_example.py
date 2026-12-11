"""Figure 1 example: one Spanish word decoded under two planners, read from stored traces.

The figure shows the same model decoding the same item with a confidence-ordered planner
(top-k, several tokens per forward pass) and with a left-to-right frontier planner (L2R). This
module finds candidate words and extracts the token window behind one of them. Nothing is
invented: every token text, position, reveal pass and confidence is copied from
`runs/<run_id>/samples/<item_id>/result.json` (schema trace/0).

Schema facts used (trace/0 result.json): `output_text`; `tokens[]` with `pos`, `id`,
`reveal_fwd` (forward pass that committed the token), `conf` (confidence when committed) and
`char_span` ([start, end) of the token's text inside `output_text`; a token that ends
mid-character may get an empty span). `manifest.json` has `model` (`hf_id`, `revision`, `key`)
and `planner`.

Words are maximal runs of letters (`str.isalpha()` per character) of `output_text`; a token
belongs to a word when its span overlaps the word (an empty span inside the word also counts).

Candidate rule (all conditions are checked on stored outputs; "correct" and "malformed" are
proxies, see `build_lexicon`):
1. conf word W': at least two pieces, and two pieces share a `reveal_fwd` or a piece to the
   right was committed in an earlier pass than a piece to its left; W' (lowercased) is absent
   from the lexicon.
2. frontier word W at the same place: the two words before it equal (lowercased) the two words
   before W'; W has 2 to 4 tokens committed in consecutive passes, 5 to 12 letters, is
   lowercase in the output (not a proper noun) and is in the lexicon.
3. W' relates to W: W' is W with one piece doubled or dropped, or W' has two equal adjacent
   pieces, or they share a prefix of at least 3 characters.

Exploratory material for a figure, not reviewed by a human.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paperlib import GENERATED, default_data_root, sha256_file  # noqa: E402

DEFAULT_RUN_CONF = "nemo-a-flores-nemotron-labs-diffusion-3b-k4-b32-s0"
DEFAULT_RUN_FRONTIER = "nemo-a-flores-nemotron-labs-diffusion-3b-ptau1.0-b32-s0"
DEFAULT_LEXICON_RUNS = ("nemo-a-flores-nemotron-labs-diffusion-3b-ar-ar-b32-s0",)
OUT_FILE = GENERATED / "fig1_example.json"

RELATION_RANK = {"doubled_piece": 0, "dropped_piece": 0, "repeated_piece": 1, "shared_prefix": 2}


# --------------------------------------------------------------------------- loading


def load_result(runs_dir: Path, run_id: str, item_id: str) -> dict[str, Any]:
    path = Path(runs_dir) / run_id / "samples" / item_id / "result.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(runs_dir: Path, run_id: str) -> dict[str, Any]:
    return json.loads((Path(runs_dir) / run_id / "manifest.json").read_text(encoding="utf-8"))


def item_ids(runs_dir: Path, run_id: str, lang: str) -> list[str]:
    base = Path(runs_dir) / run_id / "samples"
    return sorted(
        p.name for p in base.iterdir() if f"-{lang}-" in p.name and (p / "result.json").exists()
    )


# --------------------------------------------------------------------------- words


def words_of(text: str) -> list[tuple[int, int, str]]:
    """Maximal runs of letters: (start, end, word)."""
    out: list[tuple[int, int, str]] = []
    start = None
    for i, ch in enumerate(text):
        if ch.isalpha():
            if start is None:
                start = i
        elif start is not None:
            out.append((start, i, text[start:i]))
            start = None
    if start is not None:
        out.append((start, len(text), text[start:]))
    return out


def token_text(result: dict[str, Any], tok: dict[str, Any]) -> str:
    s, e = tok["char_span"]
    return result["output_text"][s:e]


def tokens_in_span(tokens: list[dict[str, Any]], ws: int, we: int) -> list[int]:
    """Indices of tokens whose char_span overlaps [ws, we); an empty span inside counts."""
    out = []
    for i, tok in enumerate(tokens):
        span = tok.get("char_span")
        if span is None:
            raise ValueError(f"token at pos {tok.get('pos')} has no char_span")
        s, e = span
        if (s < we and e > ws) or (s == e and ws <= s < we):
            out.append(i)
    return out


def word_pieces(result: dict[str, Any], ws: int, we: int) -> list[dict[str, Any]]:
    """The tokens of a word, each with its full text and the letters it adds to the word."""
    text = result["output_text"]
    pieces = []
    for i in tokens_in_span(result["tokens"], ws, we):
        tok = result["tokens"][i]
        s, e = tok["char_span"]
        pieces.append(
            {
                "index": i,
                "text": text[s:e],
                "letters": text[max(s, ws) : min(e, we)],
                "pos": tok["pos"],
                "reveal_fwd": tok["reveal_fwd"],
                "conf": tok.get("conf"),
            }
        )
    return pieces


def order_defects(pieces: list[dict[str, Any]]) -> dict[str, bool]:
    """same_pass: two pieces share a reveal_fwd. out_of_order: some piece was committed in an
    earlier pass than a piece to its left."""
    fwds = [p["reveal_fwd"] for p in pieces]
    same = len(set(fwds)) < len(fwds)
    ooo = any(fwds[j] < fwds[i] for i in range(len(fwds)) for j in range(i + 1, len(fwds)))
    return {"same_pass": same, "out_of_order": ooo}


def consecutive_passes(pieces: list[dict[str, Any]]) -> bool:
    fwds = [p["reveal_fwd"] for p in pieces]
    return all(b == a + 1 for a, b in zip(fwds, fwds[1:], strict=False))


def relation(w_bad: str, w_good: str, good_pieces: list[str], bad_pieces: list[str]) -> str | None:
    """How W' relates to W (both lowercased), best relation first; None if unrelated."""
    if w_bad == w_good:
        return None
    letters = [p for p in good_pieces if p]
    cut = 0
    for p in letters:
        end = cut + len(p)
        if w_good[:end] + p + w_good[end:] == w_bad:
            return "doubled_piece"
        if w_good[:cut] + w_good[end:] == w_bad and len(letters) > 1:
            return "dropped_piece"
        cut = end
    bad = [p for p in bad_pieces if p]
    if any(a == b for a, b in zip(bad, bad[1:], strict=False)):
        return "repeated_piece"
    n = 0
    for a, b in zip(w_bad, w_good, strict=False):
        if a != b:
            break
        n += 1
    return "shared_prefix" if n >= 3 else None


# --------------------------------------------------------------------------- lexicon


def build_lexicon(runs_dir: Path, run_ids: list[str], lang: str) -> Counter:
    """Lowercased word counts over every `lang` output of the given runs. Proxy for "a real
    Spanish word": no dictionary is loaded here; a word counts as known when the frontier or
    AR decodes of the benchmark produce it somewhere."""
    lex: Counter = Counter()
    for run in run_ids:
        for item in item_ids(runs_dir, run, lang):
            text = load_result(runs_dir, run, item)["output_text"]
            lex.update(w.lower() for _, _, w in words_of(text))
    return lex


# --------------------------------------------------------------------------- search


def _context(words: list[tuple[int, int, str]], k: int, before: int, after: int) -> str:
    left = [w for _, _, w in words[max(0, k - before) : k]]
    right = [w for _, _, w in words[k + 1 : k + 1 + after]]
    return " ".join(left + [f"[{words[k][2]}]"] + right)


def _left_match(a: list[str], i: int, b: list[str], j: int, cap: int = 6) -> int:
    n = 0
    while n < cap and i - n - 1 >= 0 and j - n - 1 >= 0 and a[i - n - 1] == b[j - n - 1]:
        n += 1
    return n


def candidates_for_item(
    conf_res: dict[str, Any], front_res: dict[str, Any], lexicon: Counter, item_id: str
) -> list[dict[str, Any]]:
    cw = words_of(conf_res["output_text"])
    fw = words_of(front_res["output_text"])
    cl = [w.lower() for _, _, w in cw]
    fl = [w.lower() for _, _, w in fw]
    out = []
    for i, (cs, ce, wbad) in enumerate(cw):
        if lexicon[cl[i]] > 0 or i < 2:
            continue
        cp = word_pieces(conf_res, cs, ce)
        if len(cp) < 2:
            continue
        defects = order_defects(cp)
        if not (defects["same_pass"] or defects["out_of_order"]):
            continue
        for j, (fs, fe, wgood) in enumerate(fw):
            if j < 2 or fl[j - 1] != cl[i - 1] or fl[j - 2] != cl[i - 2]:
                continue
            if not (5 <= len(wgood) <= 12 and wgood.islower() and lexicon[fl[j]] > 0):
                continue
            fp = word_pieces(front_res, fs, fe)
            if not (2 <= len(fp) <= 4 and consecutive_passes(fp)):
                continue
            rel = relation(
                cl[i], fl[j], [p["letters"].lower() for p in fp], [p["letters"].lower() for p in cp]
            )
            if rel is None:
                continue
            left = _left_match(cl, i, fl, j)
            right = i + 1 < len(cl) and j + 1 < len(fl) and cl[i + 1] == fl[j + 1]
            out.append(
                {
                    "item_id": item_id,
                    "word_index_conf": i,
                    "word_index_frontier": j,
                    "w_conf": wbad,
                    "w_frontier": wgood,
                    "relation": rel,
                    "same_pass": defects["same_pass"],
                    "out_of_order": defects["out_of_order"],
                    "left_context_match": left,
                    "right_next_match": right,
                    "context_conf": _context(cw, i, 6, 3),
                    "context_frontier": _context(fw, j, 6, 3),
                    "pieces_conf": [_piece_view(p) for p in cp],
                    "pieces_frontier": [_piece_view(p) for p in fp],
                    "lexicon_count_frontier_word": lexicon[fl[j]],
                }
            )
    return out


def _piece_view(p: dict[str, Any]) -> dict[str, Any]:
    return {"text": p["text"], "reveal_fwd": p["reveal_fwd"], "conf": p["conf"]}


def rank_key(c: dict[str, Any]) -> tuple:
    n_conf, n_front = len(c["pieces_conf"]), len(c["pieces_frontier"])
    return (
        RELATION_RANK[c["relation"]],
        0 if (2 <= n_conf <= 3 and 2 <= n_front <= 3) else 1,
        -c["left_context_match"],
        0 if c["right_next_match"] else 1,
        0 if c["same_pass"] else 1,
        c["item_id"],
        c["word_index_conf"],
        c["word_index_frontier"],
    )


def find_candidates(
    runs_dir: Path,
    run_conf: str,
    run_frontier: str,
    lang: str = "es",
    *,
    lexicon_runs: list[str] | tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Ranked candidates (best first, deterministic). The lexicon is built from the frontier
    run plus `lexicon_runs` (for example the AR run of the same benchmark)."""
    runs_dir = Path(runs_dir)
    lexicon = build_lexicon(runs_dir, [run_frontier, *lexicon_runs], lang)
    shared = sorted(
        set(item_ids(runs_dir, run_conf, lang)) & set(item_ids(runs_dir, run_frontier, lang))
    )
    out: list[dict[str, Any]] = []
    for item in shared:
        out += candidates_for_item(
            load_result(runs_dir, run_conf, item),
            load_result(runs_dir, run_frontier, item),
            lexicon,
            item,
        )
    return sorted(out, key=rank_key)


# --------------------------------------------------------------------------- extract


def _planner_block(
    runs_dir: Path, run_id: str, item_id: str, word_index: int, context_tokens: int
) -> dict[str, Any]:
    res = load_result(runs_dir, run_id, item_id)
    man = load_manifest(runs_dir, run_id)
    words = words_of(res["output_text"])
    if not 0 <= word_index < len(words):
        raise ValueError(f"{run_id}/{item_id}: word index {word_index} out of range")
    ws, we, word = words[word_index]
    idx = tokens_in_span(res["tokens"], ws, we)
    lo = max(0, idx[0] - context_tokens)
    hi = min(len(res["tokens"]), idx[-1] + 1 + context_tokens)
    window = []
    for i in range(lo, hi):
        tok = res["tokens"][i]
        entry = {
            "text": token_text(res, tok),
            "pos": tok["pos"],
            "reveal_fwd": tok["reveal_fwd"],
            "in_word": i in idx,
        }
        if tok.get("conf") is not None:
            entry["conf"] = tok["conf"]
        window.append(entry)
    model = man.get("model", {})
    return {
        "run_id": run_id,
        "item_id": item_id,
        "model_id": model.get("hf_id"),
        "model_key": model.get("key"),
        "model_revision": model.get("revision"),
        "planner": man.get("planner"),
        "word": word,
        "word_index": word_index,
        "tokens": window,
        "min_reveal_fwd": min(t["reveal_fwd"] for t in window),
    }


def extract(
    runs_dir: Path,
    run_conf: str,
    run_frontier: str,
    item_id: str,
    word_index_conf: int,
    word_index_frontier: int,
    context_tokens: int = 3,
) -> dict[str, Any]:
    runs_dir = Path(runs_dir)
    return {
        "confidence": _planner_block(runs_dir, run_conf, item_id, word_index_conf, context_tokens),
        "frontier": _planner_block(
            runs_dir, run_frontier, item_id, word_index_frontier, context_tokens
        ),
        "context_tokens": context_tokens,
    }


def write_json(data_root: Path, runs_dir: Path, payload: dict[str, Any], out: Path) -> None:
    source = {}
    for side in ("confidence", "frontier"):
        blk = payload[side]
        path = Path(runs_dir) / blk["run_id"] / "samples" / blk["item_id"] / "result.json"
        try:
            rel = path.resolve().relative_to(Path(data_root).resolve()).as_posix()
        except ValueError:
            rel = path.resolve().as_posix()
        source[side] = {"path": rel, "sha256": sha256_file(path)}
    doc = {
        **payload,
        "source": source,
        "status": "exploratory, not reviewed by a human",
        "generator": "paper-acl/analysis/fig1_example.py",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8"
    )


# --------------------------------------------------------------------------- CLI


def _fmt_pieces(pieces: list[dict[str, Any]]) -> str:
    parts = []
    for p in pieces:
        conf = "" if p["conf"] is None else f",c={p['conf']:.2f}"
        parts.append(f"{p['text']!r}@{p['reveal_fwd']}{conf}")
    return " ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidates", action="store_true")
    mode.add_argument("--write", action="store_true")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--run-conf", default=DEFAULT_RUN_CONF)
    ap.add_argument("--run-frontier", default=DEFAULT_RUN_FRONTIER)
    ap.add_argument("--lexicon-run", action="append", default=None)
    ap.add_argument("--lang", default="es")
    ap.add_argument("--item")
    ap.add_argument("--word-conf", type=int)
    ap.add_argument("--word-frontier", type=int)
    ap.add_argument("--context-tokens", type=int, default=3)
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    root = args.data_root or default_data_root()
    runs_dir = root / "runs"
    lex_runs = args.lexicon_run if args.lexicon_run is not None else list(DEFAULT_LEXICON_RUNS)
    lex_runs = [r for r in lex_runs if (runs_dir / r).exists()]
    if args.candidates:
        cands = find_candidates(
            runs_dir, args.run_conf, args.run_frontier, args.lang, lexicon_runs=lex_runs
        )
        print(f"{len(cands)} candidates ({args.run_conf} vs {args.run_frontier})")
        for rank, c in enumerate(cands[: args.top], 1):
            print(
                f"{rank}. {c['item_id']} conf#{c['word_index_conf']} "
                f"front#{c['word_index_frontier']} W'={c['w_conf']} W={c['w_frontier']} "
                f"rel={c['relation']} same_pass={c['same_pass']} ooo={c['out_of_order']} "
                f"left={c['left_context_match']} next={c['right_next_match']}"
            )
            print(f"   conf : {c['context_conf']}  | {_fmt_pieces(c['pieces_conf'])}")
            print(f"   front: {c['context_frontier']}  | {_fmt_pieces(c['pieces_frontier'])}")
        return 0
    if args.item is None or args.word_conf is None or args.word_frontier is None:
        ap.error("--write needs --item, --word-conf and --word-frontier")
    payload = extract(
        runs_dir,
        args.run_conf,
        args.run_frontier,
        args.item,
        args.word_conf,
        args.word_frontier,
        args.context_tokens,
    )
    write_json(root, runs_dir, payload, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
