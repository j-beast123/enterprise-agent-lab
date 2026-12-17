"""Colab 준비, 학생 설계 반영, 빈 기억 시작, 작품 내보내기의 경계를 검사한다."""

import json
from pathlib import Path
import zipfile

import pytest

from memory_lab import workshop
from memory_lab.colab_setup import prepare_model
from memory_lab.core import FIFOMemory, JsonClient
from test_memory_lab import ScriptedLLM, source, facts, ops


def test_design_reaches_extraction_reconciliation_and_retrieval():
    llm = ScriptedLLM([facts("Count is 6."), facts("Count is 7."), ops("UPDATE", "m1")])
    memory = workshop.DesignedMemory(llm, JsonClient(llm), "FOCUS_SENTINEL", "POLICY_SENTINEL", "최근 기억 우선")
    memory.ingest([source("first", "Original."), source("second", "Correction.")])
    assert "FOCUS_SENTINEL" in llm.calls[0][0]["content"]
    assert "POLICY_SENTINEL" in llm.calls[2][0]["content"]
    assert "Count is 7." in memory.context("unrelated question", 3000)


def test_every_project_starts_from_empty_independent_memory(monkeypatch):
    calls, grades = [], []

    def run(llm, method, name, **kwargs):
        memory = kwargs["memory_factory"](llm, JsonClient(llm), kwargs["budget"])
        assert memory.entries == []
        memory.entries.append(memory._entry("A synthetic fact.", source("example", "raw")))
        calls.append((method, kwargs["limit_items"], kwargs["limit_probes"]))
        return {"placeholder": name}

    monkeypatch.setattr(workshop, "run_experiment", run)
    monkeypatch.setattr(workshop, "grade", lambda paths, name: grades.append(name))
    llm = ScriptedLLM()
    first = workshop.create_project(llm, "my work", "priority", "policy", preview=True)
    second = workshop.create_project(llm, "my work", "priority", "policy", preview=False)
    assert first["run_id"] != second["run_id"]
    assert first["memories"]["mem0"] is not second["memories"]["mem0"]
    assert calls == [("fifo", 5, 2), ("mem0", 5, 2), ("fifo", None, None), ("mem0", None, None)]
    assert len(grades) == 2


def test_prepare_model_download_is_only_in_preparation_subprocess(tmp_path, monkeypatch):
    import torch
    import memory_lab.colab_setup as setup
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "TEST GPU")
    monkeypatch.setattr(setup.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    result = prepare_model(tmp_path, "example/local-model")
    assert result.endswith(".models/example--local-model")
    assert len(calls) == 1
    assert calls[0][1]["env"]["HF_HUB_OFFLINE"] == "0"
    assert setup.os.environ["HF_HUB_OFFLINE"] == "1"
    assert "snapshot_download" in calls[0][0][2]


def test_prepare_model_requires_gpu_before_downloading(tmp_path, monkeypatch):
    import torch
    import memory_lab.colab_setup as setup
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **k: pytest.fail("GPU 없이 다운로드하면 안 됩니다."))
    with pytest.raises(RuntimeError, match="GPU"):
        prepare_model(tmp_path)


def test_portfolio_preserves_outputs_and_escapes_html(tmp_path, monkeypatch):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks/memory_probes.jsonl").write_text(json.dumps({"probe_id": "test", "question": "<b>Question</b>"}) + "\n")
    monkeypatch.setattr(workshop, "ROOT", tmp_path)
    memory = FIFOMemory(ScriptedLLM())
    memory.ingest([source("source", "<script>untrusted data</script>")])
    paths = {key: tmp_path / f"run_{suffix}" for key, suffix in {
        "memory": "memory.json", "dump": "dump.json", "ingest": "ingest.json", "run": "run.json",
        "pred": "probes.jsonl", "trace": "trace.jsonl"}.items()}
    for path in paths.values():
        path.write_text("[]")
    paths["run"].write_text(json.dumps({"run_name": "run", "ingest_failures": 0, "qa_failures": 0}))
    paths["ingest"].write_text(json.dumps({"ingest_meta": {"prompt_tokens": 10, "completion_tokens": 2}}))
    paths["pred"].write_text(json.dumps({"probe_id": "test", "answer": {"name": "example"},
                                        "meta": {"prompt_tokens": 20, "completion_tokens": 3}}) + "\n")
    project = {"name": "<script>title</script>", "run_id": "safe-run", "design": {"focus": "<b>focus</b>"},
               "preview": True, "created_at": "test", "runs": {"fifo": paths}, "memories": {"fifo": memory}}
    metrics = workshop.project_metrics(project)
    assert metrics[0]["총 토큰"] == 35
    assert metrics[0]["Q&A 정답률"] is None
    html, archive = workshop.export_project(project)
    text = html.read_text()
    assert "<script>" not in text and "&lt;script&gt;title" in text
    assert "정식 정확도 평가는 하지 않았습니다" in text
    with zipfile.ZipFile(archive) as bundle:
        assert html.name in bundle.namelist()
        assert "run_memory.json" in bundle.namelist()
        assert not any(name.endswith(".safetensors") for name in bundle.namelist())


def test_colab_notebooks_have_bootstrap_and_workshop_has_no_blanks():
    import nbformat
    root = Path(__file__).resolve().parents[1]
    for name in ("lab2_memory.ipynb", "lab2_memory_student.ipynb", "lab2_memory_workshop.ipynb"):
        notebook = nbformat.read(root / "notebooks" / name, as_version=4)
        nbformat.validate(notebook)
        source = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, name, "exec")
                assert not cell.outputs
        assert '"colab-memory-workshop"' in source
        assert '"git", "clone"' in source
        assert "install_requirements(ROOT)" in source and "prepare_model(ROOT, MODEL_SOURCE)" in source
        assert "/home/kai" not in source
        if name == "lab2_memory_workshop.ipynb":
            assert "NotImplementedError" not in source
            assert "create_project(" in source and "export_project(project)" in source


def test_bootstrap_downloads_into_fresh_workspace(tmp_path, monkeypatch):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/lab2_memory_workshop.ipynb").read_text())
    bootstrap = next(c for c in notebook["cells"] if "colab-bootstrap" in c["metadata"].get("tags", []))
    calls = []

    def clone(args, **kwargs):
        calls.append(args)
        destination = Path(args[-1])
        (destination / "memory_lab").mkdir(parents=True)
        (destination / "memory_lab/workshop.py").write_text("# synthetic fixture")
        (destination / "data").mkdir()
        (destination / "data/example.json").write_text("[]")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(subprocess, "run", clone)
    namespace = {}
    exec("".join(bootstrap["source"]), namespace)
    assert calls[0][:3] == ["git", "clone", "--depth"]
    assert "colab-memory-workshop" in calls[0]
    assert namespace["ROOT"] == tmp_path / "enterprise-memory-studio"
    assert (namespace["ROOT"] / "data/example.json").exists()


def test_explorer_controls_switch_actual_displayed_records(monkeypatch):
    import ipywidgets as widgets
    import IPython.display
    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda obj: shown.append(obj))
    monkeypatch.setattr(IPython.display, "clear_output", lambda **kwargs: None)
    workshop.browse_raw()
    control = next(obj for obj in shown if isinstance(obj, widgets.VBox))
    control.children[0].value = "calendar"
    assert any("event_id" in getattr(obj, "data", "") for obj in shown)
    control.close()
    shown.clear()
    workshop.question_view()
    control = next(obj for obj in shown if isinstance(obj, widgets.VBox))
    control.children[0].value = 1
    assert any("MP02" in getattr(obj, "data", "") for obj in shown)
    control.close()
