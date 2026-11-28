"""Build the benchmark datasets of the comparison experiment (issue #14) from frozen HF revisions.

One dataset per benchmark x prompt condition, both languages inside (Ciro, 2026-11-02):

- ids `<bench>-<lang>-<n>` with a fixed-width number (`mgsm-es-0042`), `pair` = the id without
  the language (`mgsm-0042`), and the language as the first tag, so `bench.spec.select_items`
  (round-robin over the first tag) keeps aligned es/en pairs for an even `limit`;
- FLORES+: `lang` is the OUTPUT language (en->es is `es`), `reference` the target sentence;
- `task` / `doc_id`: the lm-eval 0.4.13 task that scores the item and its doc index there at the
  pinned revision (`scoring.lm_eval_replay` keys requests by `(task_name, doc_id)`).

Prompt text (defaults the team may still change, all in `PROMPTS` and the `*_items` functions):
MGSM and MMLU-ProX-Lite are lm-eval's own renders, taken from the requests of a real
`simple_evaluate` pass with a capture model (no chat template; the harness wraps the text in each
model's chat template as one user message). MGSM 8-shot is the single-turn render of ONE pass over
all test docs in order: lm-eval's few-shot RNG is shared across the docs of a task, so a doc's
exemplar order depends on the docs rendered before it, and subsets copy the stored text instead
of re-rendering. IFEval / IFEval_es use the `prompt` field of the raw jsonl (lm-eval's
`doc_to_text`), FLORES+ lm-eval's `spanish_bench_flores_{en-es,es-en}` template.

Splits: one seeded permutation of the pair keys per benchmark. Pilot = its first `PILOT_PAIRS`
keys, subsamples = the following keys, `-main` = all minus pilot; so a subsample never overlaps
the pilot and is inside `-main`, whichever file a spec names.

Research note: vault/10-research/investigations/2026-11-02-benchmark-datasets.md.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.data.io import canonical_bytes, dataset_sha256
from dllm_planners.data.schema import DatasetItem

LANGS = ("en", "es")
MGSM11_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
LM_EVAL_FEWSHOT_SEED = 1234  # lm-eval's default `fewshot_random_seed`
SPLIT_SEED = 20261102
PILOT_PAIRS = 50
AUTHOR = "scripts/build_benchmarks.py"
VERSION = "v1"

REVISIONS = {
    "juletxara/mgsm": "b2f13d426afe3be8d69a7e739b36724db8b66bbc",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "BSC-LT/IFEval_es": "9d595fc42ac6df86998633aaa79c2ab17dfb1851",
    "li-lab/MMLU-ProX-Lite": "e82aafb9460529687d3c7e51b401d8dd1dd309dd",
    "openlanguagedata/flores_plus": "1147e2dc59f37fbb5c22fd8478770de02cd399f9",
}
# As read on each dataset card at the pinned revision (2026-11-02).
LICENSES = {
    "juletxara/mgsm": "CC-BY-SA-4.0",  # card YAML; its body cites GSM8K's MIT license
    "google/IFEval": "Apache-2.0",
    "BSC-LT/IFEval_es": "CC-BY-4.0",
    "li-lab/MMLU-ProX-Lite": "MIT",  # no YAML license; card body: "released under the MIT License"
    "openlanguagedata/flores_plus": "CC-BY-SA-4.0",
}
GATED = {"openlanguagedata/flores_plus"}

MMLU_SUBJECTS = (
    "biology",
    "business",
    "chemistry",
    "computer_science",
    "economics",
    "engineering",
    "health",
    "history",
    "law",
    "math",
    "other",
    "philosophy",
    "physics",
    "psychology",
)
IFEVAL_FILES = {
    "en": ("google/IFEval", "ifeval_input_data.jsonl", "ifeval"),
    "es": ("BSC-LT/IFEval_es", "data/test-00000-of-00001.jsonl", "ifeval_es"),
}
FLORES_FILES = {"en": "devtest/eng_Latn.jsonl", "es": "devtest/spa_Latn.jsonl"}
# output language -> lm-eval task whose doc_to_text is the default FLORES+ prompt
FLORES_TEMPLATE_TASKS = {"es": "spanish_bench_flores_en-es", "en": "spanish_bench_flores_es-en"}

# The prompt choices, recorded in every metadata file. Pending human decisions are marked.
PROMPTS = {
    "mgsm-cot-0shot": "lm-eval 0.4.13 mgsm_native_cot_<lang>, 0-shot, no chat template",
    "mgsm11-cot-0shot": (
        "lm-eval 0.4.13 mgsm_native_cot_<lang> for the 11 MGSM languages, 0-shot, no chat "
        "template; same 250 pairs, ids and split as mgsm-cot-0shot (its en and es items are "
        "identical)"
    ),
    "mgsm-cot-8shot": (
        "lm-eval 0.4.13 mgsm_native_cot_<lang>, 8-shot single-turn (fewshot_as_multiturn=False; "
        "pending decision: lm-eval's CLI default with a chat template is multi-turn), one pass "
        "over all 250 test docs in order, fewshot seed 1234"
    ),
    "ifeval": (
        "the `prompt` field (lm-eval doc_to_text of ifeval / ifeval_es); en items carry task "
        "ifeval, es items task ifeval_es (both scored by scoring.lm_eval_replay)"
    ),
    "mmluprox-lite-cot-0shot": (
        "lm-eval 0.4.13 mmlu_prox_lite_<lang>_<subject>, 0-shot, no chat template: description + "
        "question + options + CoT cue in one user message (deviation: with a chat template "
        "lm-eval puts the description in a system message)"
    ),
    "flores-plus-devtest": (
        "lm-eval 0.4.13 spanish_bench_flores_en-es / _es-en doc_to_text (open choice: an "
        "instruct-style prompt is the alternative); 0-shot; the cut at the first newline is a "
        "scoring/stop rule, not applied here"
    ),
}
DEVIATIONS = {
    "ifeval": [
        "ifeval_es is scored by lm-eval 0.4.13's multilingual es checkers, which differ from "
        "the en ones: words and sentences are counted with spaCy (es_core_news_sm; "
        "xx_sent_ud_sm when langdetect says the text is not es) instead of nltk, bullet markers "
        "are stripped first, 'less than N' words or sentences accepts N (en: fewer than N), "
        "instruction ids carry an `es:` prefix, and 18 of the 31 response_language targets "
        "differ from the en doc with the same key",
        "in both languages, keys 1122 and 1129 (letter_frequency with '#' / '!') are scored "
        "against a random letter (lm-eval replaces a non a-z letter), so their value depends "
        "on the random state of the scoring call",
    ],
    "mgsm-cot-8shot": ["single-turn few-shot instead of lm-eval's chat default (multi-turn)"],
    "mmluprox-lite-cot-0shot": [
        "0-shot CoT instead of lm-eval's 5-shot (04-benchmarks.md decision B)",
        "subject description inside the user message instead of a system message",
    ],
    "flores-plus-devtest": [
        "FLORES+ (openlanguagedata/flores_plus) instead of lm-eval's facebook/flores",
        "no lm-eval task: scored with sacrebleu chrF++ against `reference`",
    ],
}


@dataclass(frozen=True)
class Doc:
    """One test doc of an lm-eval task: its index there, the doc and the rendered context."""

    task: str
    doc_id: int
    doc: Mapping[str, Any]
    text: str


@dataclass(frozen=True)
class Benchmark:
    """A built benchmark x prompt condition: all items, its split keys and provenance."""

    name: str
    items: tuple[DatasetItem, ...]
    sources: tuple[str, ...]
    subsamples: Mapping[str, int] = field(default_factory=dict)  # suffix -> pairs after pilot
    gated: bool = False
    pilot_pairs: int = PILOT_PAIRS
    seed: int = SPLIT_SEED
    langs: tuple[str, ...] = LANGS  # every pair has exactly one item per language


# ---------------------------------------------------------------- items (pure, offline)


def _source(repo: str, extra: str = "") -> str:
    return f"{repo}@{REVISIONS[repo]}{extra}"


def _item(bench: str, lang: str, number: int, width: int, **fields: Any) -> DatasetItem:
    key = f"{number:0{width}d}"
    tags = (lang, *fields.pop("tags", ()))
    return DatasetItem(
        id=f"{bench}-{lang}-{key}", lang=lang, pair=f"{bench}-{key}", tags=tags, chat=True, **fields
    )


def mgsm_items(
    docs: Mapping[str, Sequence[Doc]], langs: Sequence[str] = LANGS
) -> list[DatasetItem]:
    """`docs[lang]`: the rendered test docs of `mgsm_native_cot_<lang>`; pairs by doc index."""
    repo = "juletxara/mgsm"
    out = []
    for lang in langs:
        for d in docs[lang]:
            out.append(
                _item(
                    "mgsm",
                    lang,
                    d.doc_id,
                    4,
                    text=d.text,
                    answer=str(int(d.doc["answer_number"])),
                    task=d.task,
                    doc_id=d.doc_id,
                    source=_source(repo, f":{lang}/test"),
                    license=LICENSES[repo],
                    author=AUTHOR,
                )
            )
    return out


def ifeval_items(rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[DatasetItem]:
    """`rows[lang]`: the raw jsonl rows in file order (= lm-eval doc order); pairs by `key`."""
    out = []
    for lang in LANGS:
        repo, filename, task = IFEVAL_FILES[lang]
        for doc_id, row in enumerate(rows[lang]):
            out.append(
                _item(
                    "ifeval",
                    lang,
                    int(row["key"]),
                    4,
                    text=row["prompt"],
                    task=task,
                    doc_id=doc_id,
                    source=_source(repo, f":{filename}"),
                    license=LICENSES[repo],
                    author=AUTHOR,
                )
            )
    return out


def mmlu_items(docs: Mapping[str, Sequence[Doc]]) -> list[DatasetItem]:
    """`docs[lang]`: the rendered docs of the 14 leaf tasks; pairs by `question_id`."""
    repo = "li-lab/MMLU-ProX-Lite"
    out = []
    for lang in LANGS:
        for d in docs[lang]:
            out.append(
                _item(
                    "mmluprox",
                    lang,
                    int(d.doc["question_id"]),
                    4,
                    text=d.text,
                    answer=str(d.doc["answer"]),
                    tags=(str(d.doc["category"]),),
                    task=d.task,
                    doc_id=d.doc_id,
                    source=_source(repo, f":{lang}/test"),
                    license=LICENSES[repo],
                    author=AUTHOR,
                )
            )
    return out


def flores_items(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    render: Callable[[str, Mapping[str, Any]], str],
) -> list[DatasetItem]:
    """`rows[lang]`: FLORES+ devtest rows (eng_Latn / spa_Latn). One item per sentence and
    OUTPUT language; `render(output_lang, doc)` is the prompt template applied to
    `{sentence_eng_Latn, sentence_spa_Latn}`. Pairs by the sentence id."""
    repo = "openlanguagedata/flores_plus"
    by_id = {lang: {int(r["id"]): r for r in rows[lang]} for lang in LANGS}
    if set(by_id["en"]) != set(by_id["es"]):
        raise ValueError("FLORES+ eng_Latn and spa_Latn sentence ids differ")
    out = []
    for sid in sorted(by_id["en"]):
        doc = {
            "sentence_eng_Latn": by_id["en"][sid]["text"],
            "sentence_spa_Latn": by_id["es"][sid]["text"],
        }
        for out_lang in LANGS:
            src_lang = "es" if out_lang == "en" else "en"
            out.append(
                _item(
                    "flores",
                    out_lang,
                    sid,
                    4,
                    text=render(out_lang, doc),
                    reference=by_id[out_lang][sid]["text"],
                    tags=(f"{src_lang}-{out_lang}",),
                    doc_id=sid,
                    source=_source(repo, f":{FLORES_FILES[src_lang]}->{FLORES_FILES[out_lang]}"),
                    license=LICENSES[repo],
                    author=AUTHOR,
                )
            )
    return out


# ---------------------------------------------------------------- pairs and splits


def check_paired(items: Iterable[DatasetItem], langs: Sequence[str] = LANGS) -> list[str]:
    """Sorted pair keys; raises unless every pair has exactly one item per language."""
    seen: dict[str, list[str]] = {}
    for item in items:
        if item.pair is None:
            raise ValueError(f"item {item.id!r} has no pair key")
        if not item.tags or item.tags[0] != item.lang:
            raise ValueError(f"item {item.id!r}: the first tag must be its language")
        seen.setdefault(item.pair, []).append(item.lang)
    bad = [p for p, ls in seen.items() if sorted(ls) != sorted(langs)]
    if bad:
        raise ValueError(f"pairs without exactly one item per language: {sorted(bad)[:5]}")
    return sorted(seen)


def pair_order(pairs: Sequence[str], seed: int = SPLIT_SEED) -> list[str]:
    """The seeded permutation of the sorted pair keys that every split is cut from."""
    order = sorted(pairs)
    random.Random(seed).shuffle(order)
    return order


def keep_pairs(items: Iterable[DatasetItem], pairs: Iterable[str]) -> tuple[DatasetItem, ...]:
    keep = set(pairs)
    return tuple(sorted((i for i in items if i.pair in keep), key=lambda i: i.id))


def split_files(bench: Benchmark) -> dict[str, tuple[DatasetItem, ...]]:
    """{file suffix ("" = full): items}: full, -pilot, -main (full minus pilot) and each
    subsample (`-sub<N>`, the N pairs right after the pilot in the permutation)."""
    order = pair_order(check_paired(bench.items, bench.langs), bench.seed)
    pilot = order[: bench.pilot_pairs]
    files = {
        "": tuple(sorted(bench.items, key=lambda i: i.id)),
        "-pilot": keep_pairs(bench.items, pilot),
        "-main": keep_pairs(bench.items, order[bench.pilot_pairs :]),
    }
    for suffix, n in bench.subsamples.items():
        start = bench.pilot_pairs
        if start + n > len(order):
            raise ValueError(f"{bench.name}: subsample of {n} pairs does not fit after the pilot")
        files[suffix] = keep_pairs(bench.items, order[start : start + n])
    return files


def random_pairs(items: Sequence[DatasetItem], n_pairs: int, seed: int) -> tuple[DatasetItem, ...]:
    """`n_pairs` pairs drawn uniformly at random, without replacement, from the items' sorted pair
    keys with `random.Random(seed).sample`, and both languages of each drawn pair, in id order.
    Used for a seeded random share of an existing split (the checkpoint 1 LLaDA control: 25% of
    the main items, seed 0); unlike `-sub<N>` it does not depend on the split permutation."""
    pairs = check_paired(items)
    if not 1 <= n_pairs <= len(pairs):
        raise ValueError(f"n_pairs must be in [1, {len(pairs)}], got {n_pairs}")
    chosen = random.Random(seed).sample(pairs, n_pairs)
    return keep_pairs(items, chosen)


def split_pairs(bench: Benchmark) -> dict[str, list[str]]:
    """{file suffix: sorted pair keys} for the metadata (the full file is all pairs)."""
    return {
        suffix: sorted({i.pair for i in items if i.pair})
        for suffix, items in split_files(bench).items()
        if suffix
    }


# ---------------------------------------------------------------- writing


def file_name(name: str, suffix: str = "") -> str:
    return f"{name}-{VERSION}{suffix}.jsonl"


def write_benchmark(bench: Benchmark, out_dir: Path) -> dict[str, Any]:
    """Write every split file as its canonical bytes (so the file sha equals the dataset sha)
    and return the metadata (written by the caller next to them, or elsewhere when gated)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for suffix, items in split_files(bench).items():
        path = out_dir / file_name(bench.name, suffix)
        data = canonical_bytes(items)
        path.write_bytes(data)
        files[path.name] = {
            "sha256": dataset_sha256(items),
            "n_items": len(items),
            "n_pairs": len(items) // len(bench.langs),
            "bytes": len(data),
        }
    return metadata(bench, files)


def metadata(bench: Benchmark, files: Mapping[str, Any]) -> dict[str, Any]:
    prompt_key = bench.name
    return {
        "name": f"{bench.name}-{VERSION}",
        "status": "draft, not reviewed by a human",
        "built_by": AUTHOR,
        "lm_eval_version": "0.4.13",
        "sources": {
            repo: {"revision": REVISIONS[repo], "license": LICENSES[repo]} for repo in bench.sources
        },
        "gated": bench.gated,
        "prompt": PROMPTS.get(prompt_key),
        "deviations": DEVIATIONS.get(prompt_key, []),
        "lm_eval_fewshot_seed": LM_EVAL_FEWSHOT_SEED,
        "split": {
            "seed": bench.seed,
            "method": (
                "random.Random(seed).shuffle(sorted pair keys); pilot = first pilot_pairs keys; "
                "-sub<N> = the next N keys; -main = all keys minus the pilot"
            ),
            "pilot_pairs": bench.pilot_pairs,
            "subsamples": dict(bench.subsamples),
            "pairs": split_pairs(bench),
        },
        "files": dict(files),
    }


def write_metadata(meta: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- loading (HF cache / network)


def _replay():
    """The one place this module touches `scoring.lm_eval_replay` (load_tasks, the task manager,
    the version check), so a change there is a change here only."""
    from dllm_planners.scoring import lm_eval_replay

    return lm_eval_replay


def verify_revision(task_name: str, dataset: Any, revision: str) -> None:
    """Raise unless every cache file of the loaded dataset sits under `revision`: `datasets`
    can fall back to the latest cached version when the Hub is unreachable."""
    files = [f["filename"] for split in dataset.values() for f in (split.cache_files or [])]
    if not files or not all(revision in Path(f).parts for f in files):
        raise RuntimeError(
            f"{task_name}: loaded dataset files are not from revision {revision}: {files[:3]}"
        )


def render_lm_eval(task_names: Sequence[str], revision: str, num_fewshot: int) -> list[Doc]:
    """The contexts lm-eval itself sends for every test doc of `task_names` (pinned to
    `revision`), captured from one real `simple_evaluate` pass without a chat template and with
    lm-eval's default few-shot seed. Returned in task order, then doc order."""
    import lm_eval
    from lm_eval.api.model import LM

    replay = _replay()
    replay._check_version()
    captured: dict[tuple[str, int], str] = {}

    class CaptureLM(LM):
        def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
            for req in requests:
                captured[(req.task_name, req.doc_id)] = req.arguments[0]
            return [""] * len(requests)

        def loglikelihood(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError

        def loglikelihood_rolling(self, requests, disable_tqdm: bool = False):
            raise NotImplementedError

    tm = replay.default_task_manager()
    # leaf task names only (a group name with a revision collapses its subtasks in 0.4.13)
    # load_tasks checks that the loaded data comes from `revision`
    tasks = replay.load_tasks(list(task_names), revision=revision, task_manager=tm)
    lm_eval.simple_evaluate(
        model=CaptureLM(),
        tasks=[tasks[name] for name in task_names],
        num_fewshot=num_fewshot,
        fewshot_random_seed=LM_EVAL_FEWSHOT_SEED,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        bootstrap_iters=0,
        task_manager=tm,
    )
    docs = []
    for name in task_names:
        eval_docs = tasks[name].eval_docs
        for doc_id, doc in enumerate(eval_docs):
            if (name, doc_id) not in captured:
                raise RuntimeError(f"lm-eval sent no request for {name} doc {doc_id}")
            docs.append(Doc(name, doc_id, dict(doc), captured[(name, doc_id)]))
    return docs


class GatedAccessError(RuntimeError):
    """A gated dataset file is neither cached nor downloadable with the current HF token."""


def hf_file(repo: str, filename: str) -> Path:
    import huggingface_hub
    from huggingface_hub.errors import (
        GatedRepoError,
        LocalEntryNotFoundError,
        OfflineModeIsEnabled,
    )

    try:
        path = Path(
            huggingface_hub.hf_hub_download(
                repo, filename, repo_type="dataset", revision=REVISIONS[repo]
            )
        )
    except (GatedRepoError, LocalEntryNotFoundError, OfflineModeIsEnabled) as err:
        if repo not in GATED:
            raise
        raise GatedAccessError(
            f"{repo} is gated and {filename} at {REVISIONS[repo]} is not in the HF cache or not "
            f"downloadable with your token: accept its terms at "
            f"https://huggingface.co/datasets/{repo}, put an HF token with access in .env "
            f"(HF_TOKEN), and rerun online ({type(err).__name__})"
        ) from err
    if REVISIONS[repo] not in path.parts:  # the snapshot folder is the commit SHA
        raise RuntimeError(f"{repo}/{filename}: {path} is not the snapshot {REVISIONS[repo]}")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def lm_eval_template(task_name: str) -> str:
    """The `doc_to_text` of a registered lm-eval task (from its YAML, without loading data)."""
    return _replay().default_task_manager().task_index[task_name].cfg["doc_to_text"]


def build_mgsm(shots: int) -> Benchmark:
    repo = "juletxara/mgsm"
    docs = {
        lang: render_lm_eval([f"mgsm_native_cot_{lang}"], REVISIONS[repo], shots) for lang in LANGS
    }
    return Benchmark(
        name=f"mgsm-cot-{shots}shot",
        items=tuple(mgsm_items(docs)),
        sources=(repo,),
        subsamples={"-sub100": 100},  # Q2.9: LLaDA and Dream, the same pairs at 0 and 8 shots
    )


def build_mgsm11(shots: int = 0) -> Benchmark:
    """MGSM in its 11 languages: the pairs, ids and split of `build_mgsm` (same 250 doc indices,
    same sorted pair keys and seed), so -main is the same 200 pairs."""
    repo = "juletxara/mgsm"
    docs = {
        lang: render_lm_eval([f"mgsm_native_cot_{lang}"], REVISIONS[repo], shots)
        for lang in MGSM11_LANGS
    }
    return Benchmark(
        name=f"mgsm11-cot-{shots}shot",
        items=tuple(mgsm_items(docs, MGSM11_LANGS)),
        sources=(repo,),
        langs=MGSM11_LANGS,
    )


def build_ifeval() -> Benchmark:
    rows = {lang: read_jsonl(hf_file(repo, fn)) for lang, (repo, fn, _) in IFEVAL_FILES.items()}
    return Benchmark(
        name="ifeval",
        items=tuple(ifeval_items(rows)),
        sources=("google/IFEval", "BSC-LT/IFEval_es"),
    )


def build_mmlu() -> Benchmark:
    repo = "li-lab/MMLU-ProX-Lite"
    docs = {
        lang: render_lm_eval(
            [f"mmlu_prox_lite_{lang}_{s}" for s in MMLU_SUBJECTS], REVISIONS[repo], 0
        )
        for lang in LANGS
    }
    return Benchmark(
        name="mmluprox-lite-cot-0shot",
        items=tuple(mmlu_items(docs)),
        sources=(repo,),
        subsamples={"-sub300": 300},  # optional, full-canvas models (04 decision B)
    )


def build_flores() -> Benchmark:
    from lm_eval.utils import apply_template

    repo = "openlanguagedata/flores_plus"
    rows = {lang: read_jsonl(hf_file(repo, FLORES_FILES[lang])) for lang in LANGS}
    templates = {lang: lm_eval_template(task) for lang, task in FLORES_TEMPLATE_TASKS.items()}
    items = flores_items(rows, lambda out_lang, doc: apply_template(templates[out_lang], doc))
    return Benchmark(name="flores-plus-devtest", items=tuple(items), sources=(repo,), gated=True)


BUILDERS: dict[str, Callable[[], Benchmark]] = {
    "mgsm-cot-0shot": lambda: build_mgsm(0),
    "mgsm-cot-8shot": lambda: build_mgsm(8),
    "mgsm11-cot-0shot": lambda: build_mgsm11(0),
    "ifeval": build_ifeval,
    "mmluprox-lite-cot-0shot": build_mmlu,
    "flores-plus-devtest": build_flores,
}
