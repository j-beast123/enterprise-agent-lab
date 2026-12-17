"""원본 자료 탐색 → 나만의 기억 → Q&A → 결과물로 이어지는 Colab 워크북 지원 코드.

화면에 원본을 보여주는 경로와, 모델이 메모리만 보고 답하는 경로를 분리한다.
평가 정답은 읽지 않으며 기존 grader를 별도 프로세스로 호출한다.
"""

import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import zipfile
from zoneinfo import ZoneInfo

from .core import EXTRACT, RECONCILE, FactMemory, FIFOMemory, JsonClient, pack
from .data import ReadOnlySources, read_jsonl
from .runner import ROOT, answer_probe, grade, run_experiment, write_json

SOURCE_NAMES = {
    "emails": "메일", "calendar": "캘린더", "projects": "프로젝트 엑셀",
    "actions": "할 일 엑셀", "employees": "주소록·허용된 인사 정보",
    "worklog": "과거 작업 기록", "chats": "대화 기록 (배경 자료)",
}


def raw_records(kind, root=ROOT):
    """사람이 살펴볼 원본 자료. 채팅은 탐색용이며 공통 도구 기반 구축 입력은 아니다."""
    sources = ReadOnlySources(Path(root) / "data")
    if kind == "emails":
        return list(sources.emails.values())
    if kind == "calendar":
        return sources.list_events("0001-01-01", "9999-12-31")
    if kind in ("projects", "actions"):
        return sources.query_tracker("Projects" if kind == "projects" else "Action_Items")
    if kind == "employees":
        return [sources.lookup_employee(row["emp_id"]) for row in sources.directory]
    if kind == "worklog":
        return sources.read_worklog()
    if kind == "chats":
        return read_jsonl(Path(root) / "data/chats.jsonl")
    raise ValueError("알 수 없는 자료 종류")


def show_inventory(root=ROOT):
    import pandas as pd
    from IPython.display import display
    rows = [{"자료": name, "건수": len(raw_records(kind, root)),
             "기억 구축에 사용": "배경 탐색만" if kind == "chats" else "사용"}
            for kind, name in SOURCE_NAMES.items()]
    display(pd.DataFrame(rows))


def card(title, value):
    """자료 속 HTML/명령은 실행하지 않고 표시할 텍스트로만 취급한다."""
    from IPython.display import HTML, display
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    display(HTML(f'<div style="border:1px solid #dce5e7;border-radius:12px;padding:16px;margin:10px 0">'
                 f'<b>{escape(str(title))}</b><pre style="white-space:pre-wrap;margin-bottom:0">'
                 f'{escape(text)}</pre></div>'))


def browse_raw(root=ROOT):
    """자료 종류와 항목을 선택하면서 본문 및 JSON 구조를 확인한다."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    kind = w.Dropdown(options=[(v, k) for k, v in SOURCE_NAMES.items()], description="자료 종류", layout=w.Layout(width="95%"))
    row = w.IntSlider(value=0, min=0, max=0, description="항목 번호", continuous_update=False)
    output = w.Output()
    cache = {}

    def paint(*_):
        if kind.value not in cache:
            cache[kind.value] = raw_records(kind.value, root)
        records = cache[kind.value]
        row.max = max(0, len(records) - 1)
        with output:
            clear_output(wait=True)
            if records:
                record = records[min(row.value, len(records) - 1)]
                card(f"{SOURCE_NAMES[kind.value]} · {row.value + 1}/{len(records)}", record)

    kind.observe(paint, names="value")
    row.observe(paint, names="value")
    display(w.VBox([kind, row, output]))
    paint()


def question_view(project=None, root=ROOT):
    """같은 질문을 먼저 살펴보고, 나중에는 답변·검색 근거·점수를 나란히 확인한다."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    probes = read_jsonl(Path(root) / "tasks/memory_probes.jsonl")
    select = w.Dropdown(options=[(f"{p['probe_id']} · {p['question']}", i) for i, p in enumerate(probes)],
                        description="질문", layout=w.Layout(width="98%"))
    output = w.Output()
    results, evidence, scores = {}, {}, {}
    if project:
        for method, paths in project["runs"].items():
            results[method] = {r["probe_id"]: r for r in read_jsonl(paths["pred"])}
            evidence[method] = {r["probe_id"]: r["context"] for r in read_jsonl(paths["trace"])
                                if r.get("stage") == "retrieval"}
            scored = paths["pred"].with_name(paths["pred"].stem + "_probe_scores.csv")
            if scored.exists():
                with scored.open(encoding="utf-8") as stream:
                    scores[method] = {r["probe_id"]: r["score"] for r in csv.DictReader(stream)}

    def paint(*_):
        probe = probes[select.value]
        with output:
            clear_output(wait=True)
            card(probe["probe_id"], probe["question"])
            card("모델이 따라야 할 답변 형식", probe["answer_format"])
            for method, predictions in results.items():
                result = predictions.get(probe["probe_id"])
                if result is None:
                    card(method, "이번 연결 점검에서는 실행하지 않은 질문입니다.")
                    continue
                card(f"{method} 답변 · 점수 {scores.get(method, {}).get(probe['probe_id'], '미채점')}", result["answer"])
                if result.get("error"):
                    card("형식 오류", result["error"])
                card(f"{method}가 실제로 읽은 기억", evidence[method].get(probe["probe_id"], ""))

    select.observe(paint, names="value")
    display(w.VBox([select, output]))
    paint()


class DesignedMemory(FactMemory):
    """학생이 정한 기억 우선순위와 갱신 정책을 실제 모델 호출에 반영한다."""

    def __init__(self, llm, client, focus, update_rules, retrieval):
        super().__init__(llm, client=client)
        if retrieval not in ("관련도 우선", "최근 기억 우선"):
            raise ValueError("지원하지 않는 검색 방식")
        self.design = {"focus": focus, "update_rules": update_rules, "retrieval": retrieval}

    def _extract_prompt(self):
        return (EXTRACT + "\nMemory designer's priorities:\n" + self.design["focus"] +
                "\nWrite stored fact texts in English to match the English questions; preserve original names and values.")

    def _reconcile_prompt(self):
        return RECONCILE + "\nAdditional update policy:\n" + self.design["update_rules"]

    def context(self, query, budget):
        if self.design["retrieval"] == "최근 기억 우선":
            return pack(reversed(self.entries), budget, self.llm.count_tokens)
        return super().context(query, budget)


def create_project(llm, name, focus, update_rules, retrieval="관련도 우선", budget=3000, preview=False):
    """매번 빈 메모리에서 원본 자료를 읽어 두 방식을 비교한다. 사전 계산된 결과는 쓰지 않는다."""
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d-%H%M%S-%f")
    slug = re.sub(r"[^\w-]+", "-", name).strip("-")[:40] or "memory"
    project = {"name": name, "run_id": f"{slug}-{stamp}", "runs": {}, "memories": {},
               "design": {"focus": focus, "update_rules": update_rules, "retrieval": retrieval, "budget": budget},
               "preview": preview, "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat()}
    for method in ("fifo", "mem0"):
        def factory(model, client, token_budget, method=method):
            memory = (FIFOMemory(model, token_budget) if method == "fifo" else
                      DesignedMemory(model, client, focus, update_rules, retrieval))
            assert not memory.entries, "새 작품은 빈 기억에서 시작해야 합니다."
            project["memories"][method] = memory
            return memory
        run_name = f"{project['run_id']}_{method}"
        project["runs"][method] = run_experiment(
            llm, method, run_name, budget=budget, seed=42, memory_factory=factory,
            limit_items=5 if preview else None, limit_probes=2 if preview else None)
        if not preview:
            grade(project["runs"][method], run_name)
    return project


def memory_view(project):
    import ipywidgets as w
    from IPython.display import display, clear_output
    method = w.Dropdown(options=[("FIFO · 최근 원문 조각", "fifo"), ("내 기억 · 추출한 사실", "mem0")], description="기억 방식")
    index = w.IntSlider(min=0, max=0, description="기억 번호", continuous_update=False)
    output = w.Output()

    def paint(*_):
        memory = project["memories"][method.value]
        entries = memory.dump()
        index.max = max(0, len(entries) - 1)
        with output:
            clear_output(wait=True)
            print(f"현재 항목 {len(entries)}개 · 자료 처리 실패 {len(memory.failures)}건")
            if not entries:
                card("기억이 없습니다", "실패 로그 또는 기억 추출 지침을 확인하세요.")
                return
            entry = entries[min(index.value, len(entries) - 1)]
            card("현재 저장된 내용", entry)
            history = [h for h in memory.history if any((h.get(k) or {}).get("id") == entry["id"] for k in ("before", "after"))]
            card("이 기억의 변경 이력", history)

    method.observe(paint, names="value")
    index.observe(paint, names="value")
    display(w.VBox([method, index, output]))
    paint()


def project_metrics(project):
    """사실 개수와 정보 품질을 구분하여 반환한다. audit는 기존 채점기의 결과만 사용한다."""
    board = next(iter(project["runs"].values()))["run"].parent / "scoreboard.csv"
    rows = []
    if board.exists():
        with board.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    output = []
    for method, paths in project["runs"].items():
        config = json.loads(paths["run"].read_text())
        ingest = json.loads(paths["ingest"].read_text())["ingest_meta"]
        predictions = read_jsonl(paths["pred"])
        qa_tokens = sum(p["meta"]["prompt_tokens"] + p["meta"]["completion_tokens"] for p in predictions)
        build_tokens = ingest["prompt_tokens"] + ingest["completion_tokens"]
        qa = next((r for r in rows if r["run"] == config["run_name"] and r["kind"] == "probes"), {})
        audit = next((r for r in rows if r["run"] == config["run_name"] and r["kind"] == "audit"), {})
        output.append({"방식": method, "저장 항목": len(project["memories"][method].entries),
                       "Q&A 정답률": float(qa["success_rate"]) if qa else None,
                       "현재 사실 coverage": float(audit["success_rate"]) if audit else None,
                       "오래된 답변 수": int(qa["stale_answers"]) if qa else None,
                       "구축 토큰": build_tokens, "Q&A 토큰": qa_tokens, "총 토큰": build_tokens + qa_tokens,
                       "자료 처리 실패": config["ingest_failures"], "답변 형식 실패": config["qa_failures"]})
    return output


def ask_my_question(project, llm, question):
    """자유 질문은 메모리만 사용한다. 정답이 없으므로 공식 점수판에는 넣지 않는다."""
    from harness.llm import Meter
    results = []
    for method, memory in project["memories"].items():
        client = JsonClient(llm)
        with Meter() as meter:
            client.meter = meter
            try:
                answer = answer_probe({"probe_id": "custom", "question": question,
                                       "answer_format": {"answer": "str"}}, memory, client, project["design"]["budget"])
                error = None
            except ValueError as exc:
                answer, error = {}, str(exc)
        result = {"method": method, "question": question, "answer": answer, "meta": meter.meta(), "error": error}
        results.append(result)
        card(f"{method} · 나의 질문", result)
    path = next(iter(project["runs"].values()))["run"].parent / f"{project['run_id']}_custom.jsonl"
    with path.open("a", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
    return results


def export_project(project):
    """읽을 수 있는 HTML 작품 카드와 재검토 가능한 결과 ZIP을 만든다. 모델 파일은 넣지 않는다."""
    import pandas as pd
    folder = next(iter(project["runs"].values()))["run"].parent
    html_path = folder / f"{project['run_id']}_portfolio.html"
    zip_path = folder / f"{project['run_id']}_portfolio.zip"
    title = escape(project["name"])
    sections = [f"<h1>{title}</h1><p class='intro'>원본 업무 자료에서 만든 나의 AI 기억</p>",
                "<h2>내가 설계한 기억</h2><pre>" + escape(json.dumps(project["design"], ensure_ascii=False, indent=2)) + "</pre>",
                "<h2>기억의 품질과 비용</h2>" + pd.DataFrame(project_metrics(project)).to_html(index=False, escape=True),
                "<p>FIFO 항목은 원문 조각, mem0 항목은 추출한 사실입니다. 항목 수만으로 정보 품질을 비교할 수 없습니다.</p>"]
    if project["preview"]:
        sections.append("<p><strong>연결 점검 결과입니다. 일부 입력만 사용했으며 정식 정확도 평가는 하지 않았습니다.</strong></p>")
    probes = {p["probe_id"]: p for p in read_jsonl(ROOT / "tasks/memory_probes.jsonl")}
    for method, paths in project["runs"].items():
        sections.append(f"<h2>{escape(method)} · 질문과 답변</h2>")
        for result in read_jsonl(paths["pred"]):
            question = probes[result["probe_id"]]["question"]
            sections.append("<details><summary>" + escape(result["probe_id"] + " · " + question) + "</summary><pre>" +
                            escape(json.dumps(result, ensure_ascii=False, indent=2)) + "</pre></details>")
        sections.append(f"<h2>{escape(method)} · 기억 미리보기</h2>")
        for entry in project["memories"][method].dump()[:30]:
            sections.append("<article>" + escape(entry["text"]) + "<small>출처: " + escape(", ".join(entry["source_ids"])) + "</small></article>")
    document = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>나의 AI 기억 작품</title><style>
body{margin:0;background:#f6f7f4;color:#243330;font:16px/1.7 system-ui,sans-serif}main{max-width:1100px;margin:40px auto;padding:36px;background:white;border-radius:20px}
h1{font-size:36px;margin:0;color:#14665c}h2{margin-top:40px}.intro,small{color:#60746e}pre{white-space:pre-wrap;background:#f1f5f3;padding:16px;border-radius:10px;overflow-wrap:anywhere}
table{border-collapse:collapse;display:block;overflow:auto;font-size:14px}th,td{padding:10px;border:1px solid #dce5df;text-align:left}th{background:#eaf3ee}
article,details{padding:14px;margin:10px 0;border:1px solid #dce5df;border-radius:10px}small{display:block}summary{cursor:pointer}
</style><main>""" + "\n".join(sections) + "</main></html>"
    html_path.write_text(document, encoding="utf-8")
    manifest = folder / f"{project['run_id']}_project.json"
    write_json(manifest, {key: value for key, value in project.items() if key not in ("runs", "memories")})
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in (html_path, manifest):
            archive.write(path, path.name)
        for paths in project["runs"].values():
            for path in paths.values():
                archive.write(path, path.name)
            score_path = paths["pred"].with_name(paths["pred"].stem + "_probe_scores.csv")
            if score_path.exists():
                archive.write(score_path, score_path.name)
        custom = folder / f"{project['run_id']}_custom.jsonl"
        if custom.exists():
            archive.write(custom, custom.name)
    return html_path, zip_path
