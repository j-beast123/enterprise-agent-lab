"""강의 노트북의 화면·계측·저장 도우미. 학생이 읽을 핵심 정책은 노트북에서 주입한다."""

import copy
import json
from datetime import datetime
from uuid import uuid4
import pandas as pd
from IPython.display import display
from memory_lab.core import FIFOMemory as FIFO, JsonClient, render
from memory_lab.workshop import DesignedMemory, card, project_metrics, question_view
from memory_lab.data import load_items
from memory_lab.runner import run_experiment, grade, seed_everything as seed
from harness.llm import Meter

class ObservedFIFO(FIFO):
    """FIFO 정책은 유지하고, 삭제 직전의 원문을 관찰용으로 기록합니다."""

    # 노트북의 trim_oldest 메서드를 실제 구축·평가에서도 사용합니다.
    def trim_oldest(self):
        super()._trim()

    def stored_tokens(self):
        return self.llm.count_tokens("\n".join(map(render, self.entries)))

    def __init__(self, model, budget):
        super().__init__(model, budget)
        self.evictions = []

    def _trim(self):
        before = self.dump()
        self.trim_oldest()
        remaining = {entry['id'] for entry in self.entries}
        self.evictions.extend((entry for entry in before if entry['id'] not in remaining))

def replay(memory, items):
    """원본 한 건씩 넣고 전후 상태와 실제 모델 출력을 기록합니다. 채점용 기억과는 별개입니다."""
    frames = []
    seed(42)
    client = getattr(memory, 'client', None)
    for number, item in enumerate(items, 1):
        h0, f0 = (len(memory.history), len(memory.failures))
        t0 = len(client.trace) if client else 0
        e0 = len(getattr(memory, 'evictions', []))
        before = memory.dump()
        with Meter() as meter:
            if client:
                client.meter = meter
            try:
                memory.ingest([item])
            finally:
                if client:
                    client.meter = None
        frames.append({'input': item, 'before': before, 'after': memory.dump(), 'evicted': copy.deepcopy(getattr(memory, 'evictions', [])[e0:]), 'operations': copy.deepcopy(memory.history[h0:]), 'model_outputs': [{'stage': e['stage'], 'output': e.get('output'), 'error': e.get('error')} for e in (client.trace[t0:] if client else []) if e['stage'] in ('extract', 'reconcile')], 'failures': copy.deepcopy(memory.failures[f0:]), 'meta': meter.meta()})
        print(f'{memory.method}: {number}/{len(items)}건 처리 · 현재 {len(memory.entries)}개')
    return frames

def replay_view(frames, method):
    import ipywidgets as w
    from IPython.display import display, clear_output
    index = w.IntSlider(min=0, max=len(frames) - 1, description='입력 순서', continuous_update=False)
    output = w.Output()

    def paint(*_):
        frame = frames[index.value]
        with output:
            clear_output(wait=True)
            card('① 이번에 들어온 원본', frame['input'])
            card('② 직전 기억', frame['before'])
            if method == 'fifo':
                card('③ 공간 부족으로 밀려난 원문 조각', frame['evicted'])
            else:
                card('③ 사실 추출·갱신 판단 모델의 실제 응답', frame['model_outputs'])
                card('④ 검증 후 적용된 행동과 변경 전후', frame['operations'])
            card('처리 후 남은 기억', frame['after'])
            card('이 입력의 모델 호출·토큰 비용', frame['meta'])
            if frame['failures']:
                card('처리 실패 (숨기지 않고 기록)', frame['failures'])
    index.observe(paint, names='value')
    display(w.VBox([index, output]))
    paint()

def run_one(llm, method, conditions, focus="", rules="", *, fifo_class=None, fact_class=None):
    """한 방식만 빈 기억에서 구축·Q&A·채점합니다. 실행 이름이 매번 달라 기존 결과를 보존합니다."""
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid4().hex[:8]
    project = {'name': 'FIFO 실습' if method == 'fifo' else 'mem0 방식 실습', 'run_id': f'{method}-{stamp}', 'created_at': datetime.now().isoformat(), 'preview': conditions['preview'], 'design': {'focus': focus, 'update_rules': rules, 'retrieval': '최근 원문' if method == 'fifo' else '관련도 우선', 'budget': conditions['budget']}, 'runs': {}, 'memories': {}}

    def factory(model, client, budget):
        memory = (fifo_class or ObservedFIFO)(model, budget) if method == "fifo" else (fact_class or FactMemory)(model, client, focus, rules, "관련도 우선")
        assert not memory.entries
        project['memories'][method] = memory
        return memory
    paths = run_experiment(llm, method, project['run_id'], budget=conditions['budget'], seed=42, limit_items=5 if conditions['preview'] else None, limit_probes=2 if conditions['preview'] else None, memory_factory=factory)
    project['runs'][method] = paths
    if not conditions['preview']:
        grade(paths, project['run_id'])
    return project

def memory_inspector(memory):
    import ipywidgets as w
    from IPython.display import display, clear_output
    entries = memory.dump()
    index = w.IntSlider(min=0, max=max(0, len(entries) - 1), description='기억 번호', continuous_update=False)
    output = w.Output()

    def paint(*_):
        with output:
            clear_output(wait=True)
            print(f'{memory.method} · 현재 {len(entries)}개 · 처리 실패 {len(memory.failures)}건')
            card('저장된 기억', entries[index.value] if entries else '저장된 기억이 없습니다.')
    index.observe(paint, names='value')
    display(w.VBox([index, output]))
    paint()

def history_view(memory):
    import ipywidgets as w
    from IPython.display import display, clear_output
    from collections import Counter
    print('실제 적용 횟수:', dict(Counter((h['op'] for h in memory.history))))
    kind = w.Dropdown(options=['전체', 'ADD', 'UPDATE', 'DELETE', 'NONE'], description='행동')
    index = w.IntSlider(min=0, max=0, description='이력 번호', continuous_update=False)
    output = w.Output()

    def paint(*_):
        rows = [h for h in memory.history if kind.value == '전체' or h['op'] == kind.value]
        index.max = max(0, len(rows) - 1)
        with output:
            clear_output(wait=True)
            card('실제로 적용된 행동 · 출처 · 변경 전후', rows[min(index.value, len(rows) - 1)] if rows else '이 실행에는 해당 행동이 없습니다.')
    kind.observe(paint, names='value')
    index.observe(paint, names='value')
    display(w.VBox([kind, index, output]))
    paint()


class FactMemory(DesignedMemory):
    """학생에게 보여줄 사실 추출·갱신 API. 형식 검증과 변경 이력은 기존 구현을 사용한다."""

    def extract_facts(self, record):
        return self._extract(record)

    def update_facts(self, facts, original):
        # 관련 기억 조회 → ADD/UPDATE/DELETE/NONE 판단 → 검증 → 저장까지 수행합니다.
        return self._apply(facts, original)


def demo_emails(root, start=0, count=3):
    items = [item for item in load_items(root / "data") if item["kind"] == "email"]
    if not 0 <= start <= len(items) - count or count <= 0:
        raise ValueError("메일 시작 번호와 개수를 확인하세요.")
    return items[start:start+count]


def show_result(project, root):
    for memory in project["memories"].values():
        memory_inspector(memory)
        if memory.method == "mem0":
            history_view(memory)
    question_view(project, root)
    display(pd.DataFrame(project_metrics(project)))


def compare(fifo, mem0):
    """서로 다른 조건의 결과를 실수로 합치지 않는다. Lab 3용 구조도 그대로 유지한다."""
    a = json.loads(fifo["runs"]["fifo"]["run"].read_text())
    b = json.loads(mem0["runs"]["mem0"]["run"].read_text())
    keys = ("model_id", "gpu", "budget", "seed", "temperature", "input_sha256", "question_sha256",
            "limit_items", "limit_probes", "max_new_tokens", "max_context")
    different = [key for key in keys if a[key] != b[key]]
    if different:
        raise ValueError(f"비교 조건이 다릅니다: {different}. 같은 조건으로 두 실험을 다시 실행하세요.")
    return {**mem0, "name": "FIFO와 mem0 비교", "run_id": "compare-" + uuid4().hex[:12],
            "runs": {**fifo["runs"], **mem0["runs"]}, "memories": {**fifo["memories"], **mem0["memories"]}}


def retrieval_view(project, root):
    import ipywidgets as w
    from IPython.display import clear_output
    from .data import read_jsonl
    probes = read_jsonl(root / "tasks/memory_probes.jsonl")
    select = w.Dropdown(options=[(p["question"], i) for i,p in enumerate(probes)], layout=w.Layout(width="98%"))
    output = w.Output()
    def paint(*_):
        with output:
            clear_output(wait=True)
            for method, memory in project["memories"].items():
                context = memory.context(probes[select.value]["question"], project["design"]["budget"])
                card(f"{method} · 검색 결과 ({memory.llm.count_tokens(context)} tokens)", context)
    select.observe(paint, names="value")
    display(w.VBox([select, output])); paint()


def download_result(project, in_colab=False):
    from .workshop import export_project
    from IPython.display import FileLink
    html_path, zip_path = export_project(project)
    display(FileLink(str(html_path)))
    if in_colab:
        import ipywidgets as w
        from google.colab import files
        button = w.Button(description="내 실험 ZIP 내려받기", button_style="success")
        button.on_click(lambda _: files.download(str(zip_path)))
        display(button)
    else:
        display(FileLink(str(zip_path)))
    return html_path, zip_path

from .workshop import show_inventory, browse_raw, ask_my_question
