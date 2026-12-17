"""원본 자료부터 시작하는 Colab 워크북과 기존 노트북의 준비 셀을 생성한다.

모델·실험 결과를 노트북에 넣지 않는다. GitHub에서 코드를 내려받은 뒤 각자의
Colab GPU에서 빈 기억을 생성한다. 재생성해도 학생용 빈칸은 채우지 않는다.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = 'https://github.com/j-beast123/enterprise-agent-lab.git'
BRANCH = 'colab-memory-workshop'
COLAB = 'https://colab.research.google.com/github/j-beast123/enterprise-agent-lab/blob/colab-memory-workshop/notebooks/'

BOOTSTRAP = f'''#@title 1. 원본 자료와 실습 코드 가져오기
# 이 단계는 준비 단계입니다. 만들어진 메모리나 예측 결과는 불러오지 않습니다.
from pathlib import Path
import os, sys, subprocess, json
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

REPO_URL = "{REPO}"
REPO_BRANCH = "{BRANCH}"
local_roots = [Path.cwd(), Path.cwd().parent]
ROOT = next((p for p in local_roots if (p / "memory_lab/workshop.py").is_file()), None)
if ROOT is None:
    ROOT = (Path("/content") if IN_COLAB else Path.cwd()) / "enterprise-memory-studio"
    if not ROOT.exists():
        subprocess.run(["git", "clone", "--depth", "1", "--branch", REPO_BRANCH, REPO_URL, str(ROOT)], check=True)
    if not (ROOT / "memory_lab/workshop.py").is_file():
        raise RuntimeError("작업 폴더가 완전하지 않습니다. 기존 자료를 보관한 뒤 새 폴더에서 준비 셀을 실행하세요.")
ROOT = ROOT.resolve()
root = ROOT  # 기존 실습 노트북과 공통으로 쓰는 이름
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
print("작업 폴더:", ROOT)
print("원본 업무 파일:", ", ".join(p.name for p in sorted((ROOT / "data").iterdir())))
'''
INSTALL = '''#@title 2. 실습 환경 준비
# 모델 실행 전 준비 단계에서만 패키지를 설치합니다. Colab의 GPU PyTorch는 그대로 씁니다.
from memory_lab.colab_setup import install_requirements
install_requirements(ROOT)
print("이제 자료와 질문을 구경한 뒤 나의 기억을 만들 수 있습니다.")
'''
GPU = '''#@title GPU 모델 준비
MODEL_SOURCE = "Qwen/Qwen2.5-1.5B-Instruct" #@param ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-4B-Instruct-2507"]
# 이 셀까지는 준비 단계입니다. 공개 모델을 받아 둔 뒤 모든 실험은 로컬 GPU에서 수행합니다.
import torch
from memory_lab.colab_setup import prepare_model
from memory_lab.runner import load_local_model

assert torch.cuda.is_available(), "런타임 → 런타임 유형 변경에서 GPU를 선택하세요."
if "llm" not in globals():
    llm = globals().get("large")
if llm is None:
    prepared_model = prepare_model(ROOT, MODEL_SOURCE)
    llm = load_local_model(prepared_model, seed=42)
else:
    print("이미 불러온 실습 1 모델을 재사용합니다. 모델을 바꾸려면 새 런타임에서 시작하세요.")
assert next(llm.model.parameters()).is_cuda, "모델을 GPU에 올려야 합니다."
assert 1.4 <= llm.params_b <= 4.5, "1.5B–4B급 모델을 사용하세요."
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
print("모델:", llm.model_id, "GPU:", torch.cuda.get_device_name(0))
'''


def cell(kind, text, tag=None):
    result = {'cell_type': kind, 'metadata': {'tags': [tag]} if tag else {}, 'source': text.splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def save(path, cells, prefix):
    for i,c in enumerate(cells):
        c['id'] = f'{prefix}-{i:02d}'
    nb = {'nbformat':4,'nbformat_minor':5,'cells':cells,
          'metadata':{'accelerator':'GPU','colab':{'gpuType':'T4','toc_visible':True},
                      'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
                      'language_info':{'name':'python','version':'3.11'}}}
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


def update_existing():
    for name in ('lab2_memory.ipynb','lab2_memory_student.ipynb'):
        path = ROOT / 'notebooks' / name
        nb = json.loads(path.read_text())
        cells = [c for c in nb['cells'] if not any(t in c['metadata'].get('tags',[]) for t in ('colab-bootstrap','colab-install','colab-guide'))]
        for c in cells:
            text = ''.join(c['source'])
            if c['cell_type']=='code' and 'from memory_lab.runner import load_local_model' in text:
                c['source'] = GPU.splitlines(keepends=True)
            if c['cell_type']=='markdown':
                text = text.replace('학생용 배포에는 이 노트북과 실행에 필요한 `memory_lab/`, `harness/`, `data/`, `tasks/`, `eval/` 등이 함께 있어야 합니다.\n이 노트북은 단독 실행 파일이 아니라 저장소 안에서 실행하는 실습 자료입니다.',
                                    'Colab에서는 첫 준비 셀이 GitHub에서 실행 코드와 원본 데이터를 가져옵니다.')
                text = text.replace('패키지와 모델은 실행 전에 준비하세요.', '패키지와 모델은 아래 준비 셀에서 내려받습니다.')
                text = text.replace('모델·패키지는 미리 준비하며 실행 중에는 외부 API나 모델 다운로드를 사용하지 않습니다.',
                                    '모델·패키지는 준비 셀에서 내려받습니다. 실험 중에는 외부 API를 사용하지 않습니다.')
                c['source'] = text.splitlines(keepends=True)
        cells[1:1] = [cell('markdown','''## Colab에서 시작하기
런타임 유형을 **GPU**로 바꾸고 아래 두 준비 셀부터 순서대로 실행하세요.
데이터·코드는 GitHub에서, 모델은 공개 모델 저장소에서 준비합니다.
학생용의 TODO 셀은 직접 작성해야 합니다. 빈칸 없는 탐색형 실습은 `lab2_memory_workshop.ipynb`입니다.
''','colab-guide'),cell('code',BOOTSTRAP,'colab-bootstrap'),cell('code',INSTALL,'colab-install')]
        save(path,cells,'lab2-student' if 'student' in name else 'lab2-complete')


def workshop():
    cells=[]
    def md(text): cells.append(cell('markdown',text))
    def code(text,tag=None): cells.append(cell('code',text,tag))
    md('''# 나만의 AI 업무 기억 만들기
### 원본 자료를 받아, 기억을 설계하고, 질문으로 검증하는 작은 작품

오늘의 결과물은 **내가 설계한 기억 저장소 + Q&A 비교표 + 내려받을 수 있는 작품 카드**입니다.

**자료 받기 → 자료·질문 둘러보기 → 기억 설계 → 기억 만들기 → 질문으로 확인 → 작품 저장**

- 긴 코드를 새로 작성하지 않아도 됩니다. 실행 셀의 설정과 기억 지침을 바꿔 보세요.
- 모든 기억은 이 저장소의 **원본 업무 파일(`data/`)에서 새로 만듭니다.** 사전 계산된 기억·답변은 사용하지 않습니다.
- 이 자료는 EnterpriseBench를 바탕으로 구성한 가상 회사의 실습 자료입니다. 원본 EnterpriseBench 전체를 재생성하는 작업은 아닙니다.
- Colab에서 **런타임 → 런타임 유형 변경 → GPU**를 선택하세요. 패키지·모델 다운로드는 준비 단계에만 사용합니다.
- 모델은 기본 1.5B입니다. 더 큰 모델을 비교하려면 시작 전에 모델 선택을 바꿉니다. 실제 실행 시간은 할당된 GPU에 따라 달라집니다.
''')
    code(BOOTSTRAP,'colab-bootstrap')
    code(INSTALL,'colab-install')
    md('''## 3. 자료 상자를 열어 봅시다
메일에는 요청과 변경 소식, 캘린더에는 등록된 일정, 엑셀에는 프로젝트 상태가 있습니다.
같은 업무가 여러 파일에 나뉘어 있으므로 서로 다른 값을 발견할 수 있습니다.

아래 선택 메뉴에서 종류와 번호를 바꿔 내용을 살펴보세요.
대화 기록은 배경 탐색용입니다. 이번 공통 도구 규격에 채팅 조회가 없어서 기억 구축에는
메일·캘린더·엑셀·주소록·허용된 인사 정보·업무 로그를 사용합니다.
''')
    code('''from memory_lab.workshop import show_inventory, browse_raw
show_inventory(ROOT)
browse_raw(ROOT)
''','raw-explorer')
    md('''## 4. 어떤 질문에 답할 기억일까요?
평가 질문 14개를 먼저 골라 보세요. 상사 이름, 회의 시각, 예산, 남은 휴가처럼
자료를 연결해야 답할 수 있는 질문들입니다.

**생각해 볼 것:** 날짜만 기억하면 충분할까요? 누가 말했는지, 확정인지 제안인지도 필요할까요?
질문은 학습 목표를 이해하는 용도입니다. 정답·특정 과제 ID·특정 날짜와 금액을 기억 지침에 넣지 마세요.
''')
    code('''from memory_lab.workshop import question_view
question_view(root=ROOT)
''','question-explorer-before')
    md('''## 5. 도구를 준비합니다
이 단계에서 모델을 준비합니다. 이후 모델은 Colab GPU에서 실행하며 외부 LLM API를 호출하지 않습니다.
실습 1에서 만든 GPU 모델이 있으면 재사용합니다. 새 런타임에서는 아래 모델을 내려받습니다.
''')
    code(GPU,'gpu')
    md('''## 6. 내 기억에 이름과 성격을 정해 주세요
비교 대상은 두 가지입니다.

| 기억 | 무엇을 하나요? |
|---|---|
| FIFO | 최근 원문만 제한된 공간에 남깁니다. |
| 나의 사실 기억(mem0 방식) | 사실을 추출하고 기존 기억과 비교하여 추가·수정·삭제·유지를 결정합니다. |

아래 입력란을 바꾸는 것이 이번 실습의 핵심입니다.
예를 들어 **출처를 잘 남기는 기억**, **변경 사항을 잘 구분하는 기억**, **마감과 담당자를 잘 남기는 기억**을 설계할 수 있습니다.

- 기억 우선순위: 어떤 정보를 빠뜨리지 않을까요?
- 갱신 지침: 새 소식이 기존 사실과 다를 때 어떻게 판단할까요?
- 검색 방식: 질문과 관련된 기억과 최근 기억 중 무엇을 먼저 꺼낼까요?

토큰 예산은 FIFO의 저장 공간과 두 방식의 질문별 문맥 예산입니다.
mem0 전체 저장소의 크기를 같은 예산으로 제한하는 것은 아닙니다.
''')
    code('''#@title 나의 기억 설계서
PROJECT_NAME = "출처를 기억하는 업무 비서" #@param {type:"string"}
MEMORY_FOCUS = "사람과 프로젝트 이름, 담당자, 날짜, 금액, 확정 여부와 출처를 함께 기억한다. 서로 다른 업무를 섞지 않는다." #@param {type:"string"}
UPDATE_RULES = "같은 대상의 명시적인 정정인지 확인한다. 서로 다른 출처의 주장은 구분해 보존한다. 단순히 나중에 읽었다는 이유로 기존 사실을 지우지 않는다." #@param {type:"string"}
RETRIEVAL = "관련도 우선" #@param ["관련도 우선", "최근 기억 우선"]
TOKEN_BUDGET = 3000 #@param {type:"slider",min:1000,max:6000,step:500}
RUN_MODE = "전체 비교" #@param ["전체 비교", "연결 점검"]

print("내 작품:", PROJECT_NAME)
print("기억 우선순위:", MEMORY_FOCUS)
print("갱신 지침:", UPDATE_RULES)
''','design')
    md('''## 7. 빈 기억에서 시작해 실제로 쌓아 봅시다
원본 기록을 먼저 읽고, 메일·업무 로그를 날짜순으로 읽습니다.
모델 호출이 반복되므로 이 단계가 가장 오래 걸립니다. 처리 건수와 실패 건수가 출력됩니다.
실패는 숨기지 않고 결과 파일에 남깁니다.

`연결 점검`은 5개 자료·2개 질문만 실행하며 정확도를 채점하지 않습니다.
정식 비교에는 `전체 비교`를 선택하세요. 매 실행은 새 이름으로 저장되어 이전 작품을 보존합니다.
''')
    code('''from memory_lab.workshop import create_project
project = create_project(
    llm, PROJECT_NAME, MEMORY_FOCUS, UPDATE_RULES,
    retrieval=RETRIEVAL, budget=TOKEN_BUDGET, preview=(RUN_MODE == "연결 점검"),
)
gallery = globals().get("gallery", [])
gallery.append(project)
print("기억 만들기 완료:", project["name"], "|", project["run_id"])
''','build-project')
    md('''## 8. 내가 만든 기억을 구경합니다
원본 파일과 비교해 무엇이 남고 무엇이 빠졌는지 살펴보세요.
현재 저장된 사실과 출처, 그 사실이 바뀐 이력을 볼 수 있습니다.
**항목이 많다는 것만으로 좋은 기억은 아닙니다.** 오래된 내용이나 중복도 많아질 수 있습니다.
''')
    code('''from memory_lab.workshop import memory_view
memory_view(project)
''','memory-explorer')
    md('''## 9. 같은 질문에 두 기억이 어떻게 답했을까요?
질문을 선택하면 **답변 + 점수 + 답변에 실제로 쓰인 기억**을 확인할 수 있습니다.
모델은 이 평가에서 원본 메일·캘린더를 다시 조회하지 않습니다.

틀린 답을 하나 골라 생각해 보세요.
1. 필요한 정보가 저장되지 않았나요?
2. 저장됐지만 검색에서 빠졌나요?
3. 필요한 기억을 보고도 모델이 잘못 답했나요?
''')
    code('''question_view(project, ROOT)
''','question-explorer-after')
    code('''import pandas as pd
from IPython.display import display
from memory_lab.workshop import project_metrics
metrics = pd.DataFrame(project_metrics(project))
display(metrics)
if not project["preview"]:
    import matplotlib.pyplot as plt
    chart = metrics.set_index("방식")[["Q&A 정답률", "현재 사실 coverage"]].rename(
        columns={"Q&A 정답률":"QA accuracy", "현재 사실 coverage":"Stored fact coverage"})
    ax = chart.plot.bar(ylim=(0, 1), rot=0, color=["#198577", "#d8aa48"])
    ax.set_xlabel("Memory method")
    ax.set_ylabel("Rate")
    plt.tight_layout()
    plt.show()
''','metrics')
    md('''**지표 읽기**

- **Q&A 정답률:** 질문에 정확하게 답했는지.
- **현재 사실 coverage:** 필요한 최신 사실이 저장돼 있는지. 기존 채점기의 규칙 기반 검사여서 표현이 달라지면 놓칠 수 있습니다.
- **오래된 답변 수:** 예전 값으로 답한 횟수. 0이라고 모든 답이 옳다는 뜻은 아닙니다.
- **총 토큰:** 기억 구축 + Q&A 비용. 기억을 만드는 비용도 함께 봅니다.
- **저장 항목:** FIFO는 원문 조각, mem0는 추출된 사실이므로 수량을 그대로 품질로 비교하지 않습니다.
''')
    md('''## 10. 내가 궁금한 질문도 던져 봅니다 (선택)
내 질문은 공식 정답이 없으므로 자동 점수에는 넣지 않습니다.
모델은 여기서도 메모리만 읽습니다. 원본과 직접 비교하며 답을 검토해 보세요.
''')
    code('''#@title 나의 질문
MY_QUESTION = "" #@param {type:"string"}
if MY_QUESTION.strip():
    from memory_lab.workshop import ask_my_question
    custom_answers = ask_my_question(project, llm, MY_QUESTION)
else:
    print("질문을 입력하고 이 셀을 다시 실행하면 두 기억의 답변을 볼 수 있습니다.")
''','custom-question')
    md('''## 11. 한 가지를 바꿔 두 번째 작품 만들기
설계 셀에서 우선순위·갱신 지침·검색 방식 중 **하나만** 바꿔 다시 실행해 보세요.
모델·입력 자료·예산을 같게 두면 바뀐 정책의 효과를 비교하기 쉽습니다.

아래 표에는 이 세션에서 만든 작품이 모입니다. 먼저 한 번 완성하고, 시간이 있으면 두 번째 버전을 만드세요.
''')
    code('''comparison = []
for saved_project in gallery:
    for row in project_metrics(saved_project):
        comparison.append({"작품": saved_project["name"], "실행": saved_project["run_id"], **row})
display(pd.DataFrame(comparison))
''','gallery')
    md('''## 12. 내 작품 가져가기
HTML 작품 카드에는 설계 지침, 비교 지표, 질문별 답변과 기억 미리보기가 들어갑니다.
ZIP에는 전체 기억 저장소·로그·비용 기록·평가 결과도 함께 담습니다. 모델 가중치는 포함하지 않습니다.

Colab 런타임이 종료되면 작업 파일이 사라질 수 있으니 결과를 내려받으세요.
노트북 자체의 수정 내용도 저장해 두면 설계를 이어갈 수 있습니다.
''')
    code('''from memory_lab.workshop import export_project
from IPython.display import FileLink
html_path, zip_path = export_project(project)
print("작품 카드:", html_path.name)
print("전체 결과:", zip_path.name)
if IN_COLAB:
    import ipywidgets as widgets
    from google.colab import files
    download = widgets.Button(description="내 작품 ZIP 내려받기", button_style="success")
    download.on_click(lambda _: files.download(str(zip_path)))
    display(download)
else:
    display(FileLink(str(html_path)))
    display(FileLink(str(zip_path)))
''','export')
    md(f'''### 더 깊게 해보고 싶다면
[FIFO·갱신 지침·검색의 빈칸 3개를 채우는 학생용 노트북]({COLAB}lab2_memory_student.ipynb)으로 이어갈 수 있습니다.

이 작품은 실습 데이터에 대한 모델의 결과입니다. 높은 정답률이 자동으로 보장되지는 않습니다.
실패한 질문의 근거를 보고 **내가 무엇을 기억하도록 설계했는지** 설명하는 것이 마무리입니다.
''')
    save(ROOT/'notebooks/lab2_memory_workshop.ipynb',cells,'memory-studio')

if __name__ == '__main__':
    update_existing()
    workshop()
    print('Colab 노트북 3개 생성 완료')
