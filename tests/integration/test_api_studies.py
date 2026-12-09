"""The studies routes of the trace API (Benchmarks overview): results/<study>/ folders, review
markers, featured charts read from committed CSVs, reports/ PDFs and vault note frontmatter.
Built on a tmp layout; no model, no network."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dllm_planners.api.app import create_app
from dllm_planners.api.studies import CHARTS, STUDIES, first_paragraph, section

RESULT_MD = """Headline line one
continues here.

Second paragraph.

## Tables

| a | b |
|---|---|

## Not reviewed by a human

Everything above.

- a list item

## Other
"""

SCORES = (
    "experiment,model,setting,lang,n_items,score,metric,ci95_low,ci95_high,n_resamples,seed\n"
    "cp1-main-mgsm,fast-dllm-v2-7b,k1-b16,en,200,0.765,mean quality_primary,0.705,0.82,10000,0\n"
    "cp1-main-mgsm,fast-dllm-v2-7b,k1-b16,es,200,0.615,mean quality_primary,0.55,0.68,10000,0\n"
    "cp1-llada-mgsm,llada-8b-instruct,steps128,es,50,0.28,mean quality_primary,0.1,0.4,10000,0\n"
)

SIDE = (
    "metric,M0,M0_ci_lo,M0_ci_hi,M0_n,M0_null,M1,M1_ci_lo,M1_ci_hi,M1_n,M1_null,"
    "M2,M2_ci_lo,M2_ci_hi,M2_n,M2_null\n"
    "accuracy,0.835,0.78,0.885,200,0,0.84,0.79,0.89,200,0,0.84,0.79,0.89,200,0\n"
    "nfe,109.3,102.6,116.6,200,0,90.8,84.6,97.5,200,0,84.9,78.8,91.6,200,0\n"
)


@pytest.fixture
def layout(tmp_path: Path):
    results = tmp_path / "results"
    cp1 = results / "comparison-final" / "checkpoint-1"
    (cp1 / "tables" / "main").mkdir(parents=True)
    (cp1 / "plots").mkdir()
    (cp1 / "jobs").mkdir()
    (cp1 / "RESULT.md").write_text(RESULT_MD, encoding="utf-8")
    (cp1 / "DONE").write_text("", encoding="utf-8")
    (cp1 / "HUMAN_APPROVED").write_text("approved by X on 2026-01-01\nmore\n", encoding="utf-8")
    (cp1 / "tables" / "main" / "scores.csv").write_text(SCORES, encoding="utf-8")
    (cp1 / "plots" / "fig.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (cp1 / "jobs" / "hidden.csv").write_text("a\n1\n", encoding="utf-8")
    cp0 = results / "comparison-final" / "checkpoint-0"
    cp0.mkdir()
    (results / "comparison-final" / "smoke").mkdir()
    ft = results / "ft-es" / "checkpoint-1" / "tables" / "report-20261205T183436Z"
    ft.mkdir(parents=True)
    (ft / "mgsm-es_side_by_side.csv").write_text(SIDE, encoding="utf-8")
    reports = tmp_path / "reports"
    (reports / "experiment_1").mkdir(parents=True)
    (reports / "experiment_1" / "r.pdf").write_bytes(b"%PDF-1.4\n")
    (reports / "experiment_1" / "secret.txt").write_text("x", encoding="utf-8")
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "2026-11-10-a.md").write_text(
        "---\nstatus: draft\ncreated: 2026-11-10\ntags: [experiment, comparison-experiment]\n"
        'result: "Resultado en español."\n---\n\n# Título\n\n> **Sin revisión humana.**\n',
        encoding="utf-8",
    )
    (vault / "2026-11-11-b.md").write_text(
        "---\nstatus: draft\ntags: [experiment, other]\n---\n# Otra\n", encoding="utf-8"
    )
    app = create_app(
        tmp_path / "runs",
        results_dir=results,
        configs_dir=tmp_path / "configs",
        datasets_dir=tmp_path / "datasets",
        reports_dir=reports,
        vault_experiments_dir=vault,
    )
    return TestClient(app)


def test_first_paragraph_and_section():
    assert first_paragraph(RESULT_MD) == "Headline line one continues here."
    assert section(RESULT_MD, "not reviewed by a human") == "Everything above.\n\n- a list item"
    assert section(RESULT_MD, "missing") is None


def test_catalogue_names_known_studies():
    ids = {study.id for study in STUDIES}
    assert all(chart.study in ids for chart in CHARTS)
    assert len({chart.id for chart in CHARTS}) == len(CHARTS)


def test_studies_list_folders_markers_and_charts(layout):
    body = layout.get("/api/studies").json()
    assert [s["id"] for s in body] == [s.id for s in STUDIES]
    comp = body[0]
    names = [f["name"] for f in comp["folders"]]
    assert names == ["checkpoint-0", "checkpoint-1", "smoke"]
    cp1 = comp["folders"][1]
    assert cp1["approved"] and cp1["done"]
    assert cp1["approval_note"] == "approved by X on 2026-01-01"
    assert cp1["headline"] == "Headline line one continues here."
    assert cp1["not_reviewed"].startswith("Everything above.")
    assert (cp1["n_tables"], cp1["n_images"]) == (1, 1)  # jobs/ is skipped
    cp0 = comp["folders"][0]
    assert not cp0["approved"] and not cp0["done"] and cp0["headline"] is None
    charts = {c["id"]: c for c in comp["charts"]}
    sweep = charts["exp1-k-sweep"]
    assert sweep["error"] is None
    assert sweep["source"].endswith("comparison-final/checkpoint-1/tables/main/scores.csv")
    [panel] = sweep["panels"]  # the LLaDA row is filtered out
    assert (panel["key"], panel["unit"], panel["metric"]) == (
        "mgsm",
        "proportion",
        "mean quality_primary",
    )
    [row] = panel["rows"]
    assert row["label"] == "k1-b16"
    assert [(p["series"], p["value"], p["lo"], p["hi"], p["n"]) for p in row["points"]] == [
        ("en", 0.765, 0.705, 0.82, 200),
        ("es", 0.615, 0.55, 0.68, 200),
    ]
    # a missing file is an error entry, not a 500
    assert charts["exp1-table37"]["panels"] == []
    assert "No such file" in charts["exp1-table37"]["error"]
    assert comp["reports"] == [{"path": "experiment_1/r.pdf", "title": "r", "size": 9}]
    [note] = comp["notes"]
    assert note["title"] == "Título"
    assert note["status"] == "draft"
    assert note["result"] == "Resultado en español."
    assert note["declares_unreviewed"] is True


def test_wide_chart_reads_model_columns(layout):
    ft = layout.get("/api/studies/ft-es").json()
    chart = next(c for c in ft["charts"] if c["id"] == "ftes-mgsm-es")
    [panel] = chart["panels"]  # nfe is not a featured metric
    assert panel["key"] == "accuracy"
    assert [(r["label"], r["points"][0]["value"]) for r in panel["rows"]] == [
        ("M0", 0.835),
        ("M1", 0.84),
        ("M2", 0.84),
    ]


def test_folder_detail_and_files(layout):
    detail = layout.get("/api/studies/comparison-final/folders/checkpoint-1").json()
    assert detail["document_text"] == RESULT_MD
    assert [f["path"] for f in detail["files"]] == [
        "RESULT.md",
        "plots/fig.png",
        "tables/main/scores.csv",
    ]
    table = layout.get(
        "/api/studies/comparison-final/folders/checkpoint-1/table",
        params={"path": "tables/main/scores.csv"},
    ).json()
    assert table["columns"][:3] == ["experiment", "model", "setting"]
    assert table["rows"][0][5] == "0.765"  # text, never reformatted
    assert table["total_rows"] == 3 and not table["truncated"]
    image = layout.get(
        "/api/studies/comparison-final/folders/checkpoint-1/image", params={"path": "plots/fig.png"}
    )
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    text = layout.get(
        "/api/studies/comparison-final/folders/checkpoint-1/text", params={"path": "RESULT.md"}
    )
    assert text.json()["text"] == RESULT_MD


@pytest.mark.parametrize(
    ("url", "params", "status"),
    [
        ("/api/studies/nope", None, 404),
        ("/api/studies/comparison-final/folders/nope", None, 404),
        ("/api/studies/comparison-final/folders/checkpoint-1/table", {"path": "../x.csv"}, 400),
        ("/api/studies/comparison-final/folders/checkpoint-1/table", {"path": "/etc/x.csv"}, 400),
        ("/api/studies/comparison-final/folders/checkpoint-1/table", {"path": "RESULT.md"}, 400),
        (
            "/api/studies/comparison-final/folders/checkpoint-1/table",
            {"path": "jobs/hidden.csv"},
            404,
        ),
        ("/api/studies/comparison-final/folders/checkpoint-1/table", {"path": "none.csv"}, 404),
        ("/api/reports/file", {"path": "experiment_1/secret.txt"}, 400),
        ("/api/reports/file", {"path": "../results/x.pdf"}, 400),
    ],
)
def test_bad_requests(layout, url, params, status):
    assert layout.get(url, params=params).status_code == status


def test_report_pdf_is_served(layout):
    response = layout.get("/api/reports/file", params={"path": "experiment_1/r.pdf"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"


def test_extra_folder_belongs_to_its_study(tmp_path):
    results = tmp_path / "results"
    (results / "comparison-final").mkdir(parents=True)
    extra = results / "planner-vs-model"
    extra.mkdir()
    (extra / "existing_data.txt").write_text("== mgsm ==\n", encoding="utf-8")
    (extra / "existing_data.py").write_text("print(1)\n", encoding="utf-8")
    (extra / "manifest.json").write_text('{"a": 1}', encoding="utf-8")
    client = TestClient(
        create_app(
            tmp_path / "runs",
            results_dir=results,
            reports_dir=tmp_path / "reports",
            vault_experiments_dir=tmp_path / "vault",
        )
    )
    comp = client.get("/api/studies/comparison-final").json()
    assert [f["name"] for f in comp["folders"]] == ["planner-vs-model"]
    detail = client.get("/api/studies/comparison-final/folders/planner-vs-model").json()
    # .py is not listed; JSON is a text file
    assert [f["path"] for f in detail["files"]] == ["existing_data.txt", "manifest.json"]
    assert detail["summary"]["n_texts"] == 2
    # Franco's approval of the web's results is served next to the (absent) HUMAN_APPROVED marker
    assert detail["summary"]["approved"] is False
    assert detail["summary"]["web_approval"]["approved_by"] == "Franco"
    assert detail["summary"]["web_approval"]["date"] == "2026-12-09"
    text = client.get(
        "/api/studies/comparison-final/folders/planner-vs-model/text",
        params={"path": "existing_data.txt"},
    ).json()
    assert text["text"] == "== mgsm ==\n"
    assert client.get("/api/studies/nemotron/folders/planner-vs-model").status_code == 404


def test_approval_record_falls_back_to_none_when_missing_or_incomplete(tmp_path):
    from dllm_planners.api.approvals import read_approval

    assert read_approval(tmp_path / "absent.yaml") is None
    partial = tmp_path / "partial.yaml"
    partial.write_text("approved_by: Someone\n", encoding="utf-8")
    assert read_approval(partial) is None
    full = tmp_path / "full.yaml"
    full.write_text('approved_by: A\ndate: "2026-01-02"\nscope: everything\n', encoding="utf-8")
    approval = read_approval(full)
    assert approval is not None and approval.approved_by == "A" and approval.statement is None
