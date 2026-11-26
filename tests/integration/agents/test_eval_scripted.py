"""End to end on CPU: a scripted agent answers evaluation task 1 from the committed checkpoint 4
results (read_results over the repo results/, no chat, no model) and the grader passes it."""

from pathlib import Path

from fastapi.testclient import TestClient

from dllm_planners.agents.client import ServerClient
from dllm_planners.agents.evaluation import grade, load_tasks
from dllm_planners.agents.loop import AgentLoop
from dllm_planners.agents.tools import Budget, ToolBox
from dllm_planners.agents.transcript import Transcript
from dllm_planners.api.app import create_app
from tests.support.scripted_chat import ScriptedChatModel, call

TASKS = Path(__file__).resolve().parents[3] / "configs" / "agent_eval" / "tasks.yaml"


def test_scripted_agent_passes_task_1(tmp_path):
    task = next(t for t in load_tasks(TASKS) if t.id == "cp4-pard-language-gap")
    client = ServerClient(TestClient(create_app(tmp_path / "runs")))
    model = ScriptedChatModel(
        [
            "Plan: read the committed results by language.\n"
            + call("read_results", {"experiment": "cp4-dllm-mgsm"}),
            "Yes. In cp4-dllm-mgsm, setting ptau0.9-b16, Spanish gets 1.76 kept tokens per reveal "
            "forward vs 2.25 in English (measured).\nANSWER: yes",
        ]
    )
    transcript = Transcript(tmp_path / "transcript.jsonl")
    result = AgentLoop(model, ToolBox(client, Budget()), transcript=transcript).run(task.prompt)
    g = grade(task, result, transcript.events())
    assert g.passed, g.notes
