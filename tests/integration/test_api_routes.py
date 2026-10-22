from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from tests.support.traces import make_fake_run


def client_for(runs_dir):
    app = create_app(runs_dir, tokenizer_loader=lambda entry, revision: FakeTokenizer())
    return TestClient(app)


def test_health_reports_no_loaded_model(tmp_path):
    body = client_for(tmp_path).get("/api/health").json()
    assert body["api_version"] == "1"
    assert body["schema_version"] == "trace/0"
    assert body["loaded_model"] is None
    assert isinstance(body["gpu_available"], bool)


def test_runs_groups_manifest_and_bundle_are_served(tmp_path):
    make_fake_run(tmp_path, "20261021-000000-a", k=2)
    make_fake_run(tmp_path, "20261021-000001-b", k=3)
    client = client_for(tmp_path)
    runs = client.get("/api/runs").json()
    assert {run["run_id"] for run in runs} == {"20261021-000000-a", "20261021-000001-b"}
    groups = client.get("/api/groups").json()
    assert len(groups) == 1 and len(groups[0]["runs"]) == 2
    run_id = runs[0]["run_id"]
    assert client.get("/api/runs", params={"group": groups[0]["group_key"]}).json()
    assert client.get(f"/api/runs/{run_id}").json()["run_id"] == run_id
    bundle = client.get(f"/api/runs/{run_id}/samples/s0").json()
    assert bundle["prompt"]["ids"] and bundle["summary"]["content_tokens"] >= 0
    assert len(bundle["steps"]) > 0


def test_compare_route_lists_the_differing_fields(tmp_path):
    make_fake_run(tmp_path, "20261021-000002-a", k=2)
    make_fake_run(tmp_path, "20261021-000003-b", k=3)
    body = (
        client_for(tmp_path)
        .get("/api/compare", params={"run_ids": "20261021-000002-a,20261021-000003-b"})
        .json()
    )
    assert len(body["runs"]) == 2
    assert "planner.count" in body["differing"]


def test_error_statuses(tmp_path):
    make_fake_run(tmp_path, "20261021-000004-a")
    make_fake_run(tmp_path, "20261021-000005-b", prompt_len=41)
    client = client_for(tmp_path)
    assert client.get("/api/runs/no-such-run").status_code == 404
    assert client.get("/api/runs/bad%20id").status_code == 422
    assert client.get("/api/runs/20261021-000004-a/samples/s.0").status_code == 422
    assert client.get("/api/runs/20261021-000004-a/samples/s9").status_code == 404
    assert client.get("/api/compare", params={"run_ids": "20261021-000004-a"}).status_code == 422
    different = client.get(
        "/api/compare", params={"run_ids": "20261021-000004-a,20261021-000005-b"}
    )
    assert different.status_code == 409
    assert "detail" in different.json()


def test_cors_allows_only_the_web_origin(tmp_path):
    client = client_for(tmp_path)
    allowed = client.options(
        "/api/health",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    denied = client.options(
        "/api/health",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in denied.headers
