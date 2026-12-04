"""The tools an agent calls (spec phase 3), implemented once: MCP (`mcp_server.py`) and our own
agent loop (phase 4) both go through `ToolBox.call`.

Rules every tool follows:
- arguments are validated against a strict schema before anything runs;
- a problem the agent can act on (budget spent, unknown request, invalid settings, server down)
  comes back as `{"error": "..."}`, never as an exception;
- only `generate` costs GPU, and the budget is enforced here, before the server is asked;
- every call is logged as one JSON line;
- numbers are exploratory (spec anti-goal: never paper results), and every result with numbers
  names its `model`.

Deviations from the spec are listed in docs/plans/2026-11-25-engineering-phase3-agent-tools.md."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from dllm_planners.agents.client import ServerClient, ServerError, ServerUnavailable
from dllm_planners.analysis.aggregate import (
    _word_counts,  # the reports' own OOV counting
    bootstrap_replicates,
    percentile_ci,
)
from dllm_planners.metrics.broken_words import score_sample

logger = logging.getLogger(__name__)

LANGS = ("es", "en")
SUMMARY_KEYS = (
    "model",
    "setting",
    "n_samples",
    "kept_tokens_per_reveal_fwd",
    "oov_rate",
    "oov_rate_lo",
    "oov_rate_hi",
)
BUDGET_CAVEATS = (
    "batch_gpu_s charges every request the wall time of its whole batch (conservative); the "
    "budget is checked before each generation, so the last one can go past max_gpu_s by one batch"
)


@dataclass
class Budget:
    max_generations: int = 20
    max_gpu_s: float = 600.0
    used_generations: int = 0
    used_batch_gpu_s: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def spent(self) -> str | None:
        if self.used_generations >= self.max_generations:
            return f"budget spent: {self.used_generations} of {self.max_generations} generations"
        if self.used_batch_gpu_s >= self.max_gpu_s:
            return f"budget spent: {self.used_batch_gpu_s:.1f} of {self.max_gpu_s} GPU seconds"
        return None

    def reserve(self) -> str | None:
        """Take one generation, or say why not. Check and take under one lock, so concurrent
        calls (MCP runs sync tools in worker threads) never pass the cap together."""
        with self._lock:
            problem = self.spent()
            if problem is None:
                self.used_generations += 1
            return problem

    def release(self) -> None:
        """Give back a reservation whose request never reached the server."""
        with self._lock:
            self.used_generations -= 1

    def add_gpu(self, batch_gpu_s: float) -> None:
        with self._lock:
            self.used_batch_gpu_s += batch_gpu_s

    @classmethod
    def from_log(cls, log_path: Path, max_generations: int, max_gpu_s: float) -> Budget:
        """The budget a previous session left: every logged `charged_gpu_s` is one generation. A
        line that does not parse (a crash mid-write) is charged one generation if it mentions
        generate, with no GPU seconds: conservative, and the server still starts."""
        budget = cls(max_generations=max_generations, max_gpu_s=max_gpu_s)
        if not Path(log_path).exists():
            return budget
        for n, line in enumerate(Path(log_path).read_text(encoding="utf-8").splitlines(), 1):
            try:
                entry = json.loads(line)
            except ValueError:
                logger.warning("%s line %d does not parse; charged conservatively", log_path, n)
                if '"generate"' in line:
                    budget.used_generations += 1
                continue
            if "charged_gpu_s" in entry:
                budget.used_generations += 1
                budget.used_batch_gpu_s += float(entry["charged_gpu_s"])
        return budget


def _units(row: dict) -> dict[str, float]:
    """One generation's counters, the bootstrap unit of `compare`."""
    return {k: float(row[k]) for k in ("n_kept", "n_kept_fwds", "oov", "multi_scored")}


COMPARE_STATS = {
    "kept_tokens_per_reveal_fwd": lambda t: _ratio(t["n_kept"], t["n_kept_fwds"]),
    "broken_word_rate": lambda t: _ratio(t["oov"], t["multi_scored"]),
}


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoInput(_Input):
    pass


class GenerateInput(_Input):
    prompt: str
    planner: Literal["threshold", "topk", "threshold-prefix"]
    tau: float | None = None
    k: int | None = None
    grouping: str = "co-reveal"
    max_new_tokens: int = 128
    seed: int = 0
    conversation_id: str | None = None


class RequestRef(_Input):
    request_id: str


class CompareInput(_Input):
    a: list[str]
    b: list[str]


class ResultsInput(_Input):
    experiment: str
    by_language: bool = True


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]

    def json_schema(self) -> dict:
        return self.input_model.model_json_schema()


class ToolError(Exception):
    """A problem the agent should read (returned as an error dict)."""


def _model_of(bundle: dict) -> str:
    return bundle["manifest"]["model"]["key"]


def _ratio(num: float, den: float) -> float | None:
    return num / den if den else None


class ToolBox:
    def __init__(
        self,
        client: ServerClient,
        budget: Budget,
        log_path: Path | None = None,
        *,
        wait_timeout_s: float = 600.0,
    ):
        self.client = client
        self.budget = budget
        self.log_path = Path(log_path) if log_path is not None else None
        self.wait_timeout_s = wait_timeout_s
        self._local = threading.local()  # per-call charge: calls may run in parallel threads
        self._log_lock = threading.Lock()

    # --- dispatch -----------------------------------------------------------------------------

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate, run, map errors to `{"error": ...}`, log. Never raises for agent mistakes."""
        start = time.monotonic()
        self._local.charged = None
        spec = SPECS.get(name)
        try:
            if spec is None:
                raise ToolError(f"unknown tool {name!r} (tools: {', '.join(SPECS)})")
            try:
                parsed = spec.input_model.model_validate(arguments or {})
            except ValidationError as exc:
                raise ToolError(f"invalid arguments for {name}: {exc}") from exc
            out = getattr(self, name)(parsed)
        except (ToolError, ServerUnavailable, ServerError, TimeoutError) as exc:
            out = {"error": str(exc)}
        except Exception as exc:  # an unexpected shape or a bug: still an answer, still logged
            logger.exception("tool %s failed", name)
            out = {"error": f"internal error in {name}: {exc!r}"}
        self._log(name, arguments, out, time.monotonic() - start)
        return out

    def _log(self, name: str, arguments: Any, out: dict, duration_s: float) -> None:
        if self.log_path is None:
            return
        entry = {"tool": name, "input": arguments, "duration_s": round(duration_s, 4)}
        entry["error" if "error" in out else "output"] = out.get("error", out)
        charged = getattr(self._local, "charged", None)
        if charged is not None:
            entry["charged_gpu_s"] = charged
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with self._log_lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)

    # --- helpers ------------------------------------------------------------------------------

    def _scored(self, request_id: str) -> tuple[dict, dict]:
        """(bundle, sample row with the word counts the reports pool)."""
        try:
            bundle = self.client.bundle(request_id)
        except ServerError as exc:
            raise ToolError(f"request {request_id}: {exc}") from exc
        rows = score_sample(bundle["result"], bundle["manifest"])
        sample = next(r for r in rows if r["kind"] == "sample")
        counts = Counter()
        for row in rows:
            if row["kind"] == "word":
                counts.update(_word_counts(row))
        extra = {k: int(counts[k]) for k in ("words", "multi", "multi_scored", "oov", "broken")}
        return bundle, {**sample, **extra, "model": _model_of(bundle)}

    # --- tools --------------------------------------------------------------------------------

    def list_planners(self, _: NoInput) -> dict:
        return {**self.client.planners(), "model": self.client.info()["model_key"]}

    def generate(self, inp: GenerateInput) -> dict:
        problem = self.budget.reserve()
        if problem:
            raise ToolError(problem)
        try:
            cid = inp.conversation_id or self.client.new_conversation()
            settings = inp.model_dump(exclude={"prompt", "conversation_id"})
            rid = self.client.post_turn(cid, inp.prompt, settings)
        except Exception:
            self.budget.release()  # nothing reached the GPU
            raise
        # From here the request is on the server: it is charged whatever happens next.
        self._local.charged = 0.0
        try:
            record = self.client.wait_record(rid, timeout_s=self.wait_timeout_s)
        except TimeoutError as exc:
            self._local.charged = self.wait_timeout_s
            self.budget.add_gpu(self.wait_timeout_s)
            raise ToolError(
                f"generation {rid} still pending or running after {self.wait_timeout_s} s; charged "
                f"one generation and {self.wait_timeout_s} GPU seconds"
            ) from exc
        gpu_s = max(0.0, record["finished_at"] - record["started_at"])
        self._local.charged = gpu_s
        self.budget.add_gpu(gpu_s)
        if record["status"] != "ok":
            raise ToolError(f"generation {rid} failed: {record['error']}")
        bundle, row = self._scored(rid)
        return {
            "model": row["model"],
            "conversation_id": cid,
            "request_id": rid,
            "run_id": record["run_id"],
            "text": bundle["result"]["output_text"],
            "n_generated": row["n_generated"],
            "nfe_decode": row["nfe_decode"],
            "n_kept": row["n_kept"],
            "n_kept_fwds": row["n_kept_fwds"],
            "kept_tokens_per_reveal_fwd": _ratio(row["n_kept"], row["n_kept_fwds"]),
            "batch_gpu_s": gpu_s,
            "batch_peers": record["batch_peers"],
        }

    def get_trace_summary(self, inp: RequestRef) -> dict:
        try:
            bundle = self.client.bundle(inp.request_id)
        except ServerError as exc:
            raise ToolError(f"request {inp.request_id}: {exc}") from exc
        sizes = [len(row["chosen"]) for row in bundle["steps"] if row["chosen"]]
        summary = bundle["summary"]
        return {
            "model": _model_of(bundle),
            "n_steps_revealing": len(sizes),
            "reveals_per_step": {str(k): v for k, v in sorted(Counter(sizes).items())},
            "co_revealed_tokens": sum(n for n in sizes if n > 1),
            "content_tokens": summary["content_tokens"],
            "words_out": bundle["result"]["totals"]["words_out"],
            "forced_reveals": summary["forced_reveals"],
            "mean_chosen_conf": summary["mean_chosen_conf"],
        }

    def score_broken_words(self, inp: RequestRef) -> dict:
        return self._scored(inp.request_id)[1]

    def compare(self, inp: CompareInput) -> dict:
        side_ids = {"a": inp.a, "b": inp.b}
        sides = {side: [self._scored(r)[1] for r in ids] for side, ids in side_ids.items()}
        models = {row["model"] for rows in sides.values() for row in rows}
        if len(models) > 1:
            raise ToolError(
                f"the two sides mix models {sorted(models)}: compare one model at a time"
            )
        out: dict[str, Any] = {}
        reps: dict[str, list[list[float | None]]] = {}
        for seed, (side, rows) in enumerate(sides.items()):
            kept = sum(r["n_kept"] for r in rows)
            fwds = sum(r["n_kept_fwds"] for r in rows)
            pairs = enumerate(zip(side_ids[side], rows, strict=True))
            units = {f"{i}:{rid}": _units(r) for i, (rid, r) in pairs}  # a repeated id: 2 units
            reps[side] = bootstrap_replicates(units, list(COMPARE_STATS.values()), seed=seed)
            out[side] = {
                "model": rows[0]["model"] if rows else None,
                "n": len(rows),
                "n_kept": kept,
                "n_kept_fwds": fwds,
                "kept_tokens_per_reveal_fwd": _ratio(kept, fwds),
                "broken_word_rate": _ratio(
                    sum(r["oov"] for r in rows), sum(r["multi_scored"] for r in rows)
                ),
            }
            for j, name in enumerate(COMPARE_STATS):
                out[side][f"{name}_ci95"] = list(percentile_ci(reps[side][j]))
        out["b_minus_a"] = {}
        for j, name in enumerate(COMPARE_STATS):
            pa, pb = out["a"][name], out["b"][name]
            diffs = [
                None if x is None or y is None else y - x
                for x, y in zip(reps["a"][j], reps["b"][j], strict=True)
            ]
            out["b_minus_a"][name] = {
                "estimate": None if pa is None or pb is None else pb - pa,
                "ci95": list(percentile_ci(diffs)),
            }
        out["note"] = (
            f"exploratory: n = {len(inp.a)} vs {len(inp.b)} generations; rates pooled sum/sum as "
            "in the committed reports; 95% CIs by percentile bootstrap with each generation as "
            "one unit, the two sides resampled independently (not paired: they are different "
            "generations); with few generations the CIs are wide and unreliable"
        )
        return out

    def read_results(self, inp: ResultsInput) -> dict:
        try:
            report = self.client.experiment(inp.experiment)
        except ServerError as exc:
            raise ToolError(f"experiment {inp.experiment}: {exc}") from exc
        head = {"name": report["name"], "status": report["status"], "stale": report["stale"]}
        if not inp.by_language:
            rows = [
                {**{k: r[k] for k in SUMMARY_KEYS if k in r}, "lang": "pooled"}
                for r in report["summary"]
            ]
            return {**head, "rows": rows}
        cells = {c["run_id"]: (c["model"], c["setting"]) for c in report["cells"]}
        langs = {
            p["sample_id"]: next((t for t in p["tags"] if t in LANGS), "other")
            for p in self.client.experiment_prompts(inp.experiment)
        }
        groups: dict[tuple, list[int]] = {}
        for r in report["per_sample"]:
            model, setting = cells[r["run_id"]]
            acc = groups.setdefault((model, setting, langs.get(r["sample_id"], "other")), [0, 0, 0])
            acc[0] += 1
            acc[1] += r["n_kept"]
            acc[2] += r["n_kept_fwds"]
        rows = [
            {
                "model": model,
                "setting": setting,
                "lang": lang,
                "n_samples": n,
                "n_kept": kept,
                "n_kept_fwds": fwds,
                "kept_tokens_per_reveal_fwd": _ratio(kept, fwds),
            }
            for (model, setting, lang), (n, kept, fwds) in sorted(groups.items())
        ]
        return {**head, "rows": rows}

    def budget_status(self, _: NoInput) -> dict:
        b = self.budget
        return {
            "generations": {"used": b.used_generations, "max": b.max_generations},
            "batch_gpu_s": {"used": round(b.used_batch_gpu_s, 3), "max": b.max_gpu_s},
            "caveats": BUDGET_CAVEATS,
        }


EXPLORATORY = "Numbers are exploratory, never paper results."
TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec(
        "list_planners",
        "The planners (count rules) and grouping rules the server accepts, and the model it "
        "serves. Free (no GPU).",
        NoInput,
    ),
    ToolSpec(
        "generate",
        "Decode one chat turn with the chosen planner on the local dLLM server. COSTS GPU and "
        "counts against the budget. threshold and threshold-prefix need tau; topk needs k; "
        "Fast-dLLM v2 needs max_new_tokens a multiple of 32. Pass conversation_id to continue a "
        f"conversation. Returns the text and decoding counters. {BUDGET_CAVEATS}. {EXPLORATORY}",
        GenerateInput,
    ),
    ToolSpec(
        "get_trace_summary",
        "How a finished generation was revealed: tokens revealed per step, co-revealed tokens, "
        f"forced reveals, mean confidence. Free. {EXPLORATORY}",
        RequestRef,
    ),
    ToolSpec(
        "score_broken_words",
        "The broken_words@1 scorer on one finished generation: kept tokens and forwards, "
        f"multi-token words, OOV (broken) words. Free. {EXPLORATORY}",
        RequestRef,
    ),
    ToolSpec(
        "compare",
        "Compare two groups of finished generations (request ids) of the same model: pooled "
        "kept_tokens_per_reveal_fwd (as in the committed reports) and broken-word rate, with n, "
        "95% bootstrap CIs per side and of the difference b - a (not paired). Free. "
        f"{EXPLORATORY}",
        CompareInput,
    ),
    ToolSpec(
        "read_results",
        "Committed benchmark results of an experiment (for example cp4-dllm-mgsm), by language "
        "by default. These are the project's measured evidence, unlike generate. Free.",
        ResultsInput,
    ),
    ToolSpec(
        "budget_status",
        f"Generations and GPU seconds used and left. Free. {BUDGET_CAVEATS}.",
        NoInput,
    ),
)
SPECS: dict[str, ToolSpec] = {spec.name: spec for spec in TOOLS}
