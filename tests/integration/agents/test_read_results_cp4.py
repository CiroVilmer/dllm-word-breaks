"""read_results over the committed checkpoint 4 results (no chat, no model): the language split
the phase 4 evaluation asks for (spec phase 4: 1.76 es vs 2.25 en)."""

from fastapi.testclient import TestClient

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.api.app import create_app


def test_read_results_reproduces_the_cp4_language_gap(tmp_path):
    client = ServerClient(TestClient(create_app(tmp_path / "runs")))
    out = ToolBox(client, Budget()).call("read_results", {"experiment": "cp4-dllm-mgsm"})
    rows = {(r["setting"], r["lang"]): r for r in out["rows"]}
    es, en = rows[("ptau0.9-b16", "es")], rows[("ptau0.9-b16", "en")]
    assert es["kept_tokens_per_reveal_fwd"] == 50522 / 28671
    assert en["kept_tokens_per_reveal_fwd"] == 49159 / 21853
    assert es["model"] == en["model"] == "fast-dllm-v2-7b"
    assert es["n_samples"] == en["n_samples"] == 200


def test_read_results_pooled_rows(tmp_path):
    client = ServerClient(TestClient(create_app(tmp_path / "runs")))
    out = ToolBox(client, Budget()).call(
        "read_results", {"experiment": "cp4-dllm-mgsm", "by_language": False}
    )
    assert {r["lang"] for r in out["rows"]} == {"pooled"}
    assert all(r["n_samples"] == 400 for r in out["rows"])
