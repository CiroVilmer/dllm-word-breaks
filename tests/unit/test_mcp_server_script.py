import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "mcp_server.py"


def load():
    spec = importlib.util.spec_from_file_location("mcp_server_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defaults_point_at_the_local_server_and_one_log_file():
    args = load().build_parser().parse_args([])
    assert args.base_url == "http://127.0.0.1:8000"
    assert args.log.parts[-3:] == ("runs", "agent-tools", "calls.jsonl")
    assert (args.max_generations, args.max_gpu_s) == (20, 600.0)


def test_main_rebuilds_the_budget_and_runs_stdio(monkeypatch, tmp_path):
    module = load()
    log = tmp_path / "calls.jsonl"
    log.write_text('{"tool": "generate", "charged_gpu_s": 2.5}\n', encoding="utf-8")
    ran = {}

    def fake_run(self, transport="stdio"):
        ran["transport"] = transport

    monkeypatch.setattr(module.MCPServer, "run", fake_run)
    server = module.main(["--log", str(log), "--max-generations", "3"])
    assert ran["transport"] == "stdio"
    assert server.toolbox.budget.used_generations == 1
    assert server.toolbox.budget.used_batch_gpu_s == 2.5
