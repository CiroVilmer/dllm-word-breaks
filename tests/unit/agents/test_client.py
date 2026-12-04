import pytest

from dllm_planners.agents.client import ServerClient, ServerError, ServerUnavailable
from tests.support.agent_fakes import SETTINGS, make_server


@pytest.fixture
def server(tmp_path):
    http, worker = make_server(tmp_path)
    yield ServerClient(http), worker
    worker.stop()


def test_turn_roundtrip_returns_an_ok_record_and_its_bundle(server):
    client, _ = server
    cid = client.new_conversation()
    rid = client.post_turn(cid, "hola", SETTINGS)
    record = client.wait_record(rid, timeout_s=10)
    assert record["status"] == "ok"
    assert client.bundle(rid)["result"]["sample_id"] == rid


def test_info_and_planners(server):
    client, _ = server
    assert client.info()["model_key"] == "fast-dllm-v2-1.5b"
    assert "threshold-prefix" in client.planners()["planners"]


def test_invalid_settings_raise_server_error_with_detail(server):
    client, _ = server
    cid = client.new_conversation()
    with pytest.raises(ServerError, match="multiple of 32"):
        client.post_turn(cid, "hola", {**SETTINGS, "max_new_tokens": 50})


def test_unreachable_server_raises_server_unavailable():
    with pytest.raises(ServerUnavailable, match="127.0.0.1:9"):
        ServerClient.connect("http://127.0.0.1:9", timeout_s=2).info()


def test_wait_record_times_out(tmp_path):
    http, worker = make_server(tmp_path, start=False)
    client = ServerClient(http)
    rid = client.post_turn(client.new_conversation(), "hola", SETTINGS)
    with pytest.raises(TimeoutError):
        client.wait_record(rid, poll_s=0.05, timeout_s=0.3)
    worker.stop()


def test_model_load_and_release_return_server_seconds(server):
    client, worker = server
    assert client.load_model({"planner": "threshold-prefix", "tau": 0.9}) >= 0
    assert client.info()["loaded"] is True
    assert client.release_model() >= 0
    assert client.info()["loaded"] is False
