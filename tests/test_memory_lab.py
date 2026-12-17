"""정답 데이터 없이 검증하는 동작 테스트. 모든 예시는 가상의 테스트 자료다."""

import json
from pathlib import Path

import pytest

from memory_lab.core import FIFOMemory, FactMemory, JsonClient, load_memory, render, parse_object
from memory_lab.runner import answer_probe, validate_answer, run_experiment
from memory_lab.data import ReadOnlySources, load_items


class Tokenizer:
    # 테스트에서는 한 글자를 한 토큰으로 본다. 실제 실행은 모델의 토크나이저를 쓴다.
    def apply_chat_template(self, messages, **kwargs):
        return list("".join(m["content"] for m in messages))


class ScriptedLLM:
    model_id = "synthetic-test-model"
    max_context = 20000
    tok = Tokenizer()

    def __init__(self, responses=()):
        self.responses = iter(responses)
        self.calls = []

    def count_tokens(self, text):
        return len(text)

    def __call__(self, messages, max_new_tokens=512):
        self.calls.append(messages)
        response = next(self.responses)
        return response if isinstance(response, str) else json.dumps(response)


def source(key, text):
    return {"source_id": key, "text": text, "date": "", "kind": "email"}


def facts(*texts):
    return {"facts": [{"text": t} for t in texts]}


def ops(kind, target=None):
    return {"operations": [{"op": kind, "fact_index": 0, "memory_id": target}]}


def test_fifo_evicts_oldest_and_never_calls_model():
    llm = ScriptedLLM()
    memory = FIFOMemory(llm, 300)
    memory.ingest([source("old", "A" * 130), source("new", "B" * 130)])
    assert all("old" not in e["source_ids"] for e in memory.dump())
    assert "new" in memory.context("irrelevant question", 300)
    assert llm.count_tokens("\n".join(map(render, memory.entries))) <= 300
    assert llm.count_tokens(memory.context("x", 150)) <= 150
    assert llm.calls == []
    previous = memory.dump()
    memory.ingest([source("new", "B" * 130)])
    assert memory.dump() == previous


def test_fifo_handles_oversized_document():
    llm = ScriptedLLM()
    memory = FIFOMemory(llm, 300)
    memory.ingest([source("long", "x" * 1500 + "LATEST-END")])
    assert "LATEST-END" in memory.context("", 300)
    assert len(memory.context("", 300)) <= 300


def test_fact_lifecycle_keeps_history_out_of_context(tmp_path):
    llm = ScriptedLLM([
        facts("Orion meeting starts at 08:00."),
        facts("Orion meeting starts at 09:00."), ops("UPDATE", "m1"),
        facts("Orion meeting starts at 09:00."), ops("NONE", "m1"),
        facts("Lyra budget is provisional."), ops("ADD"),
        facts("The Lyra budget claim was retracted."), ops("DELETE", "m2"),
    ])
    memory = FactMemory(llm)
    memory.ingest([source(f"s{i}", "new evidence") for i in range(5)])
    assert [e["text"] for e in memory.dump()] == ["Orion meeting starts at 09:00."]
    assert "08:00" not in memory.context("Orion", 3000)
    assert "08:00" in json.dumps(memory.history)
    assert [h["op"] for h in memory.history] == ["ADD", "UPDATE", "NONE", "ADD", "DELETE"]
    assert memory.entries[0]["source_ids"] == ["s0", "s1"]
    path = tmp_path / "memory.json"
    memory.save(path)
    restored = load_memory(path, llm)
    assert restored.dump() == memory.dump()
    assert restored.history == memory.history
    restored.ingest([source("s4", "same source")])  # 응답 큐가 비어 있어도 재호출하지 않아야 한다.


def test_invalid_plan_is_atomic_and_failure_is_visible():
    invalid = {"operations": [
        {"op": "UPDATE", "fact_index": 0, "memory_id": "m1"},
        {"op": "DELETE", "fact_index": 1, "memory_id": "invented"}]}
    llm = ScriptedLLM([facts("Original fact."), facts("Replacement.", "Retraction."), invalid, invalid])
    memory = FactMemory(llm)
    memory.ingest([source("first", "record"), source("bad", "record")])
    assert memory.entries[0]["text"] == "Original fact."
    assert memory.failures[0]["source_id"] == "bad"
    assert "bad" not in memory.seen


def test_retrieval_preserves_source_specific_conflicts():
    llm = ScriptedLLM([facts("Atlas email reports spend 30."),
                       facts("Atlas tracker reports spend 20."), ops("ADD")])
    memory = FactMemory(llm)
    memory.ingest([source("mail", "email evidence"), source("sheet", "sheet evidence")])
    context = memory.context("Atlas spend by source", 3000)
    assert "email reports spend 30" in context and "tracker reports spend 20" in context


def test_add_never_overwrites_an_existing_id_supplied_by_model():
    llm = ScriptedLLM([facts("Original fact."), facts("Independent fact."), ops("ADD", "m1")])
    memory = FactMemory(llm)
    memory.ingest([source("old", "record"), source("new", "record")])
    assert [entry["id"] for entry in memory.entries] == ["m1", "m2"]
    assert memory.entries[0]["text"] == "Original fact."
    assert not memory.failures


def test_qa_uses_only_memory_and_retries_schema_error(monkeypatch):
    llm = ScriptedLLM([{"value": True}, {"value": 7}])
    memory = FIFOMemory(llm)
    memory.ingest([source("fact", "Available leave: 7.")])
    probe = {"probe_id": "synthetic", "question": "Available leave?", "answer_format": {"value": "int"}}
    # Q&A 중 원본 파일을 열려고 하면 바로 실패시킨다.
    def blocked(*args, **kwargs):
        raise AssertionError("Q&A must not read files")
    monkeypatch.setattr("builtins.open", blocked)
    answer = answer_probe(probe, memory, JsonClient(llm), 3000)
    assert answer == {"value": 7}
    assert len(llm.calls) == 2


def test_duplicate_json_keys_are_not_silently_discarded():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_object('{"facts":[{"text":"first","text":"second"}]}')


def test_empty_memory_never_guesses_from_model_knowledge():
    llm = ScriptedLLM()
    probe = {"probe_id": "empty", "question": "Who?", "answer_format": {"name": "str"}}
    assert answer_probe(probe, FIFOMemory(llm), JsonClient(llm), 3000) == {"answer": "UNANSWERABLE"}
    assert llm.calls == []


@pytest.mark.parametrize("answer,schema", [
    ({"value": True}, {"value": "int"}),
    ({"date": "nonsense"}, {"date": "YYYY-MM-DD"}),
    ({"status": "other"}, {"status": "open|closed"}),
    ({"unexpected": "value"}, {"name": "str"}),
])
def test_invalid_answer_schema(answer, schema):
    with pytest.raises(ValueError):
        validate_answer(answer, schema)


def test_input_order_and_hr_access():
    root = Path(__file__).resolve().parents[1] / "data"
    reader = ReadOnlySources(root)
    # 인사 기록 파일에 다른 직원의 정보가 들어 있어도 접근 경계에서 차단해야 한다.
    other = next(e for e in reader.directory if e["emp_id"] != reader.owner and e.get("reports_to") != reader.owner)
    reader.hr[other["emp_id"]] = {"Salary": "synthetic"}
    assert "hr" not in reader.lookup_employee(other["emp_id"])
    items = load_items(root)
    assert len({i["source_id"] for i in items}) == len(items)
    messages = [i for i in items if i["kind"] in ("email", "worklog")]
    assert items[-len(messages):] == messages
    from datetime import datetime
    dates = [datetime.fromisoformat(i["date"]) for i in messages]
    assert dates == sorted(dates)
    assert all(i["date"] == "" for i in items if i["kind"] == "calendar")


def test_runner_build_then_qa_without_sources(tmp_path, monkeypatch):
    import memory_lab.runner as runner
    question_path = tmp_path / "questions.jsonl"
    question_path.write_text(json.dumps({"probe_id": "test", "question": "Count?", "answer_format": {"value": "int"}}) + "\n")
    monkeypatch.setattr(runner, "load_items", lambda path: [source("test", "Count is 7.")])
    llm = ScriptedLLM([{"value": 7}])
    paths = run_experiment(llm, "fifo", "synthetic", tmp_path / "results", stage="build", questions=question_path)
    def blocked(*args, **kwargs):
        raise AssertionError("stage qa must not load original data")
    monkeypatch.setattr(runner, "load_items", blocked)
    run_experiment(llm, "fifo", "synthetic", tmp_path / "results", stage="qa", questions=question_path)
    row = json.loads(paths["pred"].read_text())
    assert row["answer"] == {"value": 7}
    assert {"prompt_tokens", "completion_tokens", "latency_s", "tool_calls", "steps"} <= row["meta"].keys()
    assert row["meta"]["steps"] == 1
    assert json.loads(paths["run"].read_text())["status"] == "completed"
    with pytest.raises(FileExistsError):
        run_experiment(llm, "fifo", "synthetic", tmp_path / "results", stage="qa", questions=question_path)


def student_notebook():
    """학생에게 배포하는 실제 노트북의 셀을 그대로 검사한다."""
    path = Path(__file__).resolve().parents[1] / "notebooks/lab2_memory_student.ipynb"
    return json.loads(path.read_text(encoding="utf-8"))


def test_student_notebook_has_exactly_three_unfilled_exercises():
    notebook = student_notebook()
    namespace = {}
    exercises = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source_code = "".join(cell["source"])
        compile(source_code, "student-cell", "exec")
        assert cell["outputs"] == [] and cell["execution_count"] is None
        if any(tag.startswith("exercise-") for tag in cell["metadata"].get("tags", [])):
            exercises.append(cell)
            exec(source_code, namespace)
    assert len(exercises) == 3
    for name, args in [("keep_recent", ([], 3000, len)), ("memory_update_rules", ()),
                       ("retrieve_context", ("test", [], 3000, len))]:
        with pytest.raises(NotImplementedError, match="TODO"):
            namespace[name](*args)


def test_student_policies_reach_actual_ingestion_and_qa(tmp_path, monkeypatch):
    """완성본을 우회 호출하지 않고 학생 함수가 구축·프롬프트·검색에 쓰이는지 검증한다."""
    import memory_lab.runner as runner
    from memory_lab.core import pack, words, rank
    calls = []

    # 배포 노트북은 비워 둔 채, 테스트 네임스페이스에만 실행 가능한 정책을 주입한다.
    def keep_recent(entries, budget, count):
        kept = list(entries)
        while count("\n".join(map(render, kept))) > budget:
            kept.pop(0)
        calls.append("fifo")
        return kept

    def retrieve(query, entries, budget, count):
        calls.append("retrieval")
        return pack(rank(query, entries), budget, count)

    namespace = {"FIFOMemory": FIFOMemory, "FactMemory": FactMemory,
                 "render": render, "pack": pack, "words": words,
                 "keep_recent": keep_recent, "retrieve_context": retrieve,
                 "memory_update_rules": lambda: "STUDENT_RULES_SENTINEL: ADD UPDATE DELETE NONE"}
    for cell in student_notebook()["cells"]:
        tags = cell["metadata"].get("tags", [])
        if any(tag in tags for tag in ("check-fifo", "check-update", "check-retrieval", "wiring")):
            exec("".join(cell["source"]), namespace)

    fifo = namespace["make_student_fifo"](ScriptedLLM(), None, 300)
    before = calls.count("fifo")
    fifo.ingest([source("example", "A short note.")])
    assert calls.count("fifo") > before

    question_path = tmp_path / "questions.jsonl"
    question_path.write_text(json.dumps({"probe_id": "test", "question": "Count?", "answer_format": {"value": "int"}}) + "\n")
    monkeypatch.setattr(runner, "load_items", lambda path: [source("one", "First record."), source("two", "Correction.")])
    llm = ScriptedLLM([facts("Count is 6."), facts("Count is 7."), ops("UPDATE", "m1"), {"value": 7}])
    before = calls.count("retrieval")
    paths = run_experiment(llm, "mem0", "student-test", tmp_path / "results", questions=question_path,
                           memory_factory=namespace["make_student_mem0"])
    assert calls.count("retrieval") > before
    assert "STUDENT_RULES_SENTINEL" in llm.calls[2][0]["content"]
    assert json.loads(paths["pred"].read_text())["answer"] == {"value": 7}
    config = json.loads(paths["run"].read_text())
    assert config["custom_memory"] and config["memory_class"] == "StudentFactMemory"
    assert "STUDENT_RULES_SENTINEL" in config["reconcile_prompt"]


def test_student_factory_cannot_silently_use_default_qa_policy(tmp_path):
    with pytest.raises(ValueError, match="stage='all'"):
        run_experiment(ScriptedLLM(), "fifo", "student", tmp_path, stage="qa",
                       memory_factory=lambda llm, client, budget: FIFOMemory(llm, budget))
