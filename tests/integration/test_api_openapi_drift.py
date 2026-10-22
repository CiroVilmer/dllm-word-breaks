import json

from dllm_planners.api.app import create_app
from dllm_planners.api.openapi import OPENAPI_PATH


def test_committed_openapi_matches_the_app():
    committed = json.loads(OPENAPI_PATH.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(create_app().openapi()))
    assert committed == current, (
        "web/openapi.json is stale. Run: uv run python scripts/export_openapi.py"
    )
