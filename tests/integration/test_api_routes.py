import shutil

from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.models.fake import FakeTokenizer
from tests.support.traces import add_sample, make_fake_run


def client_for(runs_dir):
    app = create_app(
        runs_dir, tokenizer_loader=lambda hf_id, revision, trust_remote_code: FakeTokenizer()
    )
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
    assert {run["run_id"] for run in groups[0]["runs"]} == {run["run_id"] for run in runs}
    run_id = runs[0]["run_id"]
    assert client.get("/api/runs", params={"group": groups[0]["group_key"]}).json()
    assert client.get(f"/api/runs/{run_id}").json()["run_id"] == run_id
    bundle = client.get(f"/api/runs/{run_id}/samples/s0").json()
    assert bundle["prompt"]["ids"]
    # One stop token ends the output: every other output token is content.
    assert bundle["summary"]["content_tokens"] == len(bundle["result"]["tokens"]) - 1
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
    assert client.get("/api/runs/bad%20id").status_code == 400
    assert client.get("/api/runs/20261021-000004-a./samples/s0").status_code == 400
    assert client.get("/api/runs/20261021-000004-a/samples/s.0").status_code == 400
    assert client.get("/api/runs/20261021-000004-a/samples/s9").status_code == 404
    assert client.get("/api/compare", params={"run_ids": "20261021-000004-a"}).status_code == 400
    assert client.get("/api/compare").status_code == 422  # FastAPI's own validation shape
    different = client.get(
        "/api/compare", params={"run_ids": "20261021-000004-a,20261021-000005-b"}
    )
    assert different.status_code == 409
    assert isinstance(different.json()["detail"], str)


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


def test_a_corrupt_result_is_a_json_500_not_plain_text(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000006-a")
    (run_dir / "samples" / "s0" / "result.json").write_text("{not json", encoding="utf-8")
    response = client_for(tmp_path).get("/api/runs/20261021-000006-a/samples/s0")
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert isinstance(response.json()["detail"], str)


def test_a_result_failing_the_schema_is_a_json_500(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000007-a")
    path = run_dir / "samples" / "s0" / "result.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"tokens"', '"toks"'), "utf-8")
    response = client_for(tmp_path).get("/api/runs/20261021-000007-a/samples/s0")
    assert response.status_code == 500
    assert isinstance(response.json()["detail"], str)


def test_a_corrupt_manifest_is_a_json_500_on_the_manifest_and_compare_routes(tmp_path):
    make_fake_run(tmp_path, "20261021-000008-a")
    broken = make_fake_run(tmp_path, "20261021-000009-b")
    (broken / "manifest.json").write_text("[]", encoding="utf-8")
    client = client_for(tmp_path)
    for url, params in (
        ("/api/runs/20261021-000009-b", None),
        ("/api/compare", {"run_ids": "20261021-000008-a,20261021-000009-b"}),
    ):
        response = client.get(url, params=params)
        assert response.status_code == 500, url
        assert isinstance(response.json()["detail"], str)


def test_a_foreign_host_header_is_refused(tmp_path):
    client = client_for(tmp_path)
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 400
    assert client.get("/api/health", headers={"Host": "127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "localhost:8000"}).status_code == 200


def test_openapi_documents_the_error_bodies(tmp_path):
    document = client_for(tmp_path).get("/openapi.json").json()
    assert document["components"]["schemas"]["ErrorBody"]["required"] == ["detail"]
    sample = document["paths"]["/api/runs/{run_id}/samples/{sample_id}"]["get"]["responses"]
    for status in ("400", "404", "409", "500", "503"):
        assert sample[status]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ErrorBody"
        }
    compare = document["paths"]["/api/compare"]["get"]["responses"]
    assert {"400", "404", "409", "500"} <= set(compare)


def test_sample_bundle_lists_sample_ids(tmp_path):
    run_dir = make_fake_run(tmp_path, "20261021-000010-a")
    samples = run_dir / "samples"
    for name in ("s2", "s1"):
        shutil.copytree(samples / "s0", samples / name)
    shutil.copytree(samples / "s0", samples / "s3.tmp")  # a writer's in-flight directory
    (samples / "s4").mkdir()  # no result.json yet
    bundle = client_for(tmp_path).get("/api/runs/20261021-000010-a/samples/s1").json()
    assert bundle["sample_ids"] == ["s0", "s1", "s2"]


def test_run_summary_carries_the_manifest_paradigm(tmp_path):
    import json

    run_dir = make_fake_run(tmp_path, "20261021-000006-a")
    make_fake_run(tmp_path, "20261021-000007-b", k=3)
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    original = manifest["model"]["paradigm"]
    manifest["model"]["paradigm"] = "autoregressive"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    runs = {r["run_id"]: r for r in client_for(tmp_path).get("/api/runs").json()}
    assert runs["20261021-000006-a"]["paradigm"] == "autoregressive"
    assert runs["20261021-000007-b"]["paradigm"] == original != "autoregressive"


def test_compare_route_passes_sample(tmp_path):
    a = make_fake_run(tmp_path, "20261021-000011-a", k=2)
    b = make_fake_run(tmp_path, "20261021-000012-b", k=3)
    for run_dir in (a, b):
        add_sample(run_dir, "s1", run_dir / "samples" / "s0", prompt_text="prompt")
    response = client_for(tmp_path).get(
        "/api/compare", params={"run_ids": "20261021-000011-a,20261021-000012-b", "sample": "s1"}
    )
    assert response.status_code == 200
    assert [row["sample_id"] for row in response.json()["runs"]] == ["s1", "s1"]


def test_compare_route_bad_sample_id_is_400(tmp_path):
    make_fake_run(tmp_path, "20261021-000013-a")
    make_fake_run(tmp_path, "20261021-000014-b")
    response = client_for(tmp_path).get(
        "/api/compare", params={"run_ids": "20261021-000013-a,20261021-000014-b", "sample": "../x"}
    )
    assert response.status_code == 400
    assert isinstance(response.json()["detail"], str)
