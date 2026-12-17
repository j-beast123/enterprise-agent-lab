# 실습 2. 업무 기억 만들기와 Q&A 평가 — FIFO / mem0 방식

자료 받기부터 시작해 설정·프롬프트 중심으로 진행하려면
[새 Colab 워크북 안내](lab2_workshop.md)를 먼저 보세요. 원본 자료와 질문 탐색,
기억 설계, Q&A 비교, HTML/ZIP 작품 저장을 한 흐름으로 제공합니다.

실습 1의 로컬 모델을 재사용하여 **업무 자료를 기억하고, 기억만 보고 질문에 답하는 기능**을 실험합니다.
이번 구성에서는 LightMem을 제외합니다. 실습 1 에이전트와 원본 데이터는 수정하지 않습니다.

## 1. 구현된 흐름

```text
주소록·허용된 인사 기록·캘린더·엑셀 → 메일·업무 로그를 시간순 입력
                                    ↓
                      FIFO 또는 mem0 방식으로 기억 구축
                                    ↓
                         메모리 파일 저장 + 비용 기록
                                    ↓
                    질문 → 기억 검색 → 로컬 LLM의 JSON 답변
                                    ↓
                       기존 채점기로 Q&A + 저장소 검사
```

Q&A 단계는 원본 데이터 조회 도구를 사용하지 않습니다. 원본을 다시 찾아서 맞히면
메모리에 제대로 저장됐는지 평가할 수 없기 때문입니다. 자료 적재와 메모리 검색은
실행 코드 내부에서 처리하며, 모델에 새로운 도구를 추가하지 않습니다.

`chats.jsonl`은 현재 공통 도구 규격에 조회 도구가 없어서 이번 비교 입력에서 제외합니다.
인사 정보는 본인과 직속 팀원만 읽습니다. 미래 회의의 시작 시각을 기록의 수정 시각으로
오인하지 않도록, 캘린더 자료에는 별도의 최신성 날짜를 만들어 넣지 않습니다.

## 2. 두 방식

| 구분 | FIFO | mem0 방식 |
|---|---|---|
| 저장 | 최근 자료 원문 | 모델이 추출한 독립적인 사실 |
| 구축 | 오래된 항목부터 제거 | 사실 추출 → 유사 기억 검색 → 변경 판단 |
| 갱신 | 예산 초과분 제거 | `ADD / UPDATE / DELETE / NONE` |
| 구축 시 모델 호출 | 없음 | 있음 |
| Q&A 문맥 | 최근 기억 | 질문과 관련된 기억 |
| 예산 | 전체 기억 3,000토큰 | 저장소는 제한하지 않고 검색 문맥을 3,000토큰으로 제한 |

mem0 공식 라이브러리의 재현 구현은 아닙니다. 핵심 아이디어를 소형 모델용으로
단순화한 교육용 구현입니다. 검색에는 추가 모델 없이 IDF 가중 단어 일치를 사용합니다.
따라서 비교에는 저장 정책뿐 아니라 검색 정책의 차이도 포함됩니다.
동의어 검색이나 갱신 판단에는 한계가 있으며 정확도 향상을 보장하지 않습니다.

취소는 취소됐다는 사실을 UPDATE로 남기고, 출처가 다른 주장은 출처별로 보존하도록
모델에 요청합니다. 과거 값은 변경 이력에 보관하되 Q&A 및 audit에서는 제외합니다.
모델이 실제로 이를 지켰는지 평가와 로그로 확인하는 것이 실습입니다.

## 3. 파일 안내

**학생용은 `notebooks/lab2_memory_student.ipynb`, 완성 구현 실행용은
`notebooks/lab2_memory.ipynb`입니다. 실제 모델 실행은 GPU 런타임을 사용하세요.**

학생용에는 FIFO 기억 유지, mem0의 갱신 판단 지침, Q&A용 기억 검색 세 곳만 비워 두었습니다.
나머지 데이터 적재·모델 호출·추출·JSON 검증·채점은 제공됩니다. 빈칸 뒤의 작은 확인 문제는
GPU 없이 정책의 기본 동작을 점검하며, 실제 모델 추론은 GPU 셀부터 시작합니다.
`StudentFIFOMemory`와 `StudentFactMemory`를 `run_experiment(memory_factory=...)`로
전달하므로 학생 함수가 실제 평가에 사용됩니다. 미완성 구현을 완성본으로 대체하지 않습니다.
학생 정책까지 저장소 JSON에 직렬화되지는 않으므로, 재평가는 학생 노트북에서 새 실험 이름으로
실행합니다. 기본 구현용 `--stage qa`로 학생 정책을 조용히 대체하는 실행은 차단합니다.

| 파일 | 역할 |
|---|---|
| `memory_lab/data.py` | 읽기 전용 자료 적재, 인사 접근 범위, 입력 순서 |
| `memory_lab/core.py` | FIFO, 사실 추출·갱신, 검색, JSON 검증, 저장·복원 |
| `memory_lab/runner.py` | Q&A, 토큰·시간 측정, 채점 연결, 실습 1 연결 |
| `memory_lab/__main__.py` | `questions`, `run`, `compare` 명령 |
| `tests/test_memory_lab.py` | 정답을 사용하지 않는 동작 검증 |

주요 처리에는 한글 주석과 설명을 달았습니다. 모델 프롬프트는 영어 자료·질문에 맞춰 영어로 작성했습니다.

## 4. 환경과 실행

Colab에서는 추가된 준비 셀로 패키지와 모델을 내려받습니다.
로컬 CLI를 사용한다면 수업 전에 `requirements.txt`의 패키지와 1.5B–4B급 모델 파일을 준비합니다.
실행 중에는 `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`로 외부 API와 다운로드를 막습니다.
GPU가 없으면 오류를 표시하며 CPU로 자동 전환하지 않습니다.
기존 `harness/llm.py`를 사용하고, 생성은 greedy decoding(`temperature=0`)입니다.
시드를 고정하고 모델 ID·GPU 이름·실험 이름을 기록합니다.

이 작업 공간에는 전용 `.venv-memory` 환경을 구성했습니다. 아래 명령의 `python`을
`.venv-memory/bin/python`으로 바꿔 실행할 수 있습니다. VS Code 노트북에서는
오른쪽 위 커널 선택에서 이 가상환경의 Python을 선택하세요.

질문 보기에는 모델이나 GPU가 필요 없습니다.

```bash
python -m memory_lab questions
```

저장소 루트에서 두 방식 실행 및 채점:

```bash
CUDA_VISIBLE_DEVICES=1 python -m memory_lab run \
  --method both \
  --model .models/Qwen2.5-1.5B-Instruct \
  --run-name memory-v1 \
  --grade
```

GPU가 하나인 Colab에서는 `CUDA_VISIBLE_DEVICES=1`을 생략합니다. 모델 경로는 준비된
로컬 모델 경로나 캐시된 모델 ID로 바꾸세요. `both`는 같은 GPU 모델을 재사용하며
FIFO → mem0 순서로 실행합니다. 각 메모리는 독립적입니다.

`--method fifo` 또는 `--method mem0`로 하나만 실행할 수 있습니다. 기본 예산은
`--budget 3000`입니다. `--limit-items 3 --limit-probes 2`는 연결 점검용이며,
전체 평가가 아니므로 `--grade`와 함께 사용할 수 없습니다.

구축과 Q&A를 분리하려면:

```bash
python -m memory_lab run --method mem0 --model MODEL_PATH --run-name my-mem --stage build
python -m memory_lab run --method mem0 --model MODEL_PATH --run-name my-mem --stage qa --grade
```

`--stage qa`는 저장된 메모리만 읽고 원본 `data/`를 열지 않습니다.
기존 결과를 덮어쓰지 않습니다. 새 비교에는 새 `--run-name`을 지정하세요.

## 5. 질문은 어떻게 생겼나요?

원본 `tasks/memory_probes.jsonl`에는 질문 14개가 있고 정답은 들어 있지 않습니다.

```json
{"probe_id":"MP01","question":"Who is my direct manager?","answer_format":{"name":"str"}}
```

`answer_format`은 답변 필드와 자료형입니다. 위 질문에는 `{"name":"이름 문자열"}`로 응답합니다.
아래는 한국어 설명이며, 실제 실험에는 원본 영어 질문을 사용합니다.

| ID | 질문 | 답변 필드 |
|---|---|---|
| MP01 | 내 직속 상사는 누구인가? | `name` |
| MP02 | Integration Testing Go/No-Go는 언제 시작하는가? | `start` |
| MP03 | Hackathon Budget Sync는 언제 시작하는가? | `start` |
| MP04 | 승인된 Hackathon 2026 예산은 얼마인가? | `budget_usd` |
| MP05 | 통합 테스트 완료 마감일은 언제인가? | `due_date` |
| MP06 | 월요일 Vendor Compliance Weekly의 상태는? | `status` |
| MP07 | Banking System Upgrade Phase 2 예산은 얼마인가? | `budget_usd` |
| MP08 | Narayan이 휴가를 요청한 날짜는 언제인가? | `date` |
| MP09 | Julian의 부하 테스트 보고서를 내가 아직 검토해야 하는가? | `needed` |
| MP10 | Banking System Upgrade Phase 1 지출액은 Kunal의 메일과 트래커에 각각 얼마로 나오는가? | `email_spent_usd`, `tracker_spent_usd` |
| MP11 | 침투 테스트 업체 후보 목록을 가져오라고 한 사람과 해당 회의의 시작 시각은? | `name`, `start` |
| MP12 | 피싱 메일의 발신 주소는? | `sender_email` |
| MP13 | Finance에 해커톤 예산 배분을 언제까지 확인해 줘야 하는가? | `deadline` |
| MP14 | Narayan의 남은 casual leave는 며칠인가? | `value` |

기억 구축은 질문·정답을 입력으로 사용하지 않습니다. 먼저 동일한 자료로 기억을 만든 뒤
질문을 사용합니다. 새 질문은 별도 JSONL 파일을 만들어 `--questions 경로`로 지정합니다.
기존 채점기는 이 14개용이므로 새 질문에는 별도 평가 기준이 필요합니다.

## 6. 결과 읽기

기본 결과 폴더 `results/memory_runs/`는 Git에서 제외됩니다.
`--method both --run-name memory-v1`의 `<run>`은 `memory-v1_fifo`, `memory-v1_mem0`입니다.

| 파일 | 내용 |
|---|---|
| `<run>_memory.json` | 재사용할 저장소: 현재 기억, 변경 이력, 처리 완료 ID |
| `<run>_dump.json` | 현재 기억만 추출한 audit 입력 |
| `<run>_ingest.json` | 구축 토큰·시간·모델 호출 수, 실패 목록 |
| `<run>_probes.jsonl` | 질문별 `probe_id`, `answer`, `meta` |
| `<run>_trace.jsonl` | 추출·갱신 응답, 검색된 기억, Q&A 응답, 오류 |
| `<run>_run.json` | 모델, GPU, 시드, 예산, 입력 해시, 실행 상태 |
| `<run>_probes_probe_scores.csv` | 질문별 점수와 오래된 값으로 답했는지 여부 |
| `scoreboard.csv` | 방식별 Q&A와 audit 요약 |

잘못된 JSON·갱신 대상 ID는 한 번 재시도하고, 여전히 실패하면 실패 목록에 남깁니다.
ADD의 새 ID는 실행 코드가 발급하므로 모델이 불필요하게 붙인 ID는 무시합니다.
UPDATE/DELETE의 잘못된 ID를 임의로 보정하지는 않습니다.
Q&A 형식 실패도 빈 답변과 오류로 기록하여 평가 분모에서 빠지지 않게 합니다.

```bash
python -m memory_lab compare
```

주요 지표는 **Q&A 정답률, stale_answers, 구축 토큰, 답변 토큰**입니다.
`audit` 행의 `success_rate`는 coverage, `stale_answers`는 stale_rate를 뜻하며,
`probes` 행의 정답률/오답 개수와 단위가 다릅니다. 기존 채점기 형식입니다.
audit의 토큰 수는 근사치이므로 실제 비용은 ingest 및 Q&A의 Meter 값을 사용합니다.

## 7. 실습 1 연결

probe 평가와 별도로, 실습 1 요청 시작 시 기억을 문맥에 넣을 수 있습니다.
실습 1 함수 이름을 가정하지 않고 메시지 생성 함수만 제공합니다.

```python
from memory_lab import load_memory
from memory_lab.runner import memory_message

memory = load_memory("results/memory_runs/memory-v1_mem0_memory.json", llm)
messages = [system_message, memory_message(task["question"], memory, budget=3000), user_message]
# 이 messages로 실습 1의 기존 도구 호출 루프를 시작합니다.
# 공통 도구 이름/인자와 기존 결과 기록 형식은 그대로 유지합니다.
```

실습 1 실행기는 기존 프롬프트·도구 결과·출력 예약분까지 포함한 전체 문맥 예산을
관리해야 합니다. `memory_message`의 budget은 기억 부분만 제한합니다.
메모리를 붙인 30개 과제는 실제 실습 1 루프에 이 연결점을 넣어서 실행합니다.

## 8. 검증 및 분석

```bash
python -m pytest tests/test_memory_lab.py -q
```

가상의 자료로 갱신·삭제·중복 방지·출처 보존·원본 조회 차단 등을 검증합니다.
테스트 통과가 실제 모델 정답률을 보증하지는 않습니다.

1. 구축 비용까지 합치면 FIFO와 mem0 중 어느 쪽이 효율적인가?
2. 저장소에는 사실이 있는데 틀렸다면 검색 문제인가, 답변 생성 문제인가?
3. 오래된 값이 남았다면 추출·갱신·검색 중 어느 단계의 문제인가?
4. 변경 이력에서 잘못된 UPDATE/DELETE가 있었는가?
5. 같은 자료·질문·예산에서 모델 크기를 바꾸면 어떤 오류가 줄어드는가?

## 9. 이 작업 공간에서 실행한 검증 결과

`qwen15b-v2` 실행은 **NVIDIA A100 80GB PCIe(GPU 1)**에서 로컬
`Qwen2.5-1.5B-Instruct`로 수행했습니다. 자료 209개, 질문 14개, 시드 42,
문맥 예산 3,000토큰, 모델 문맥 한도 8,192토큰을 사용했습니다.

| 지표 | FIFO | mem0 방식 |
|---|---:|---:|
| Q&A 정답 | 1/14 (7.14%) | 4/14 (28.57%) |
| 기억 구축 모델 호출 | 0 | 469 |
| 기억 구축 토큰 | 0 | 458,703 |
| Q&A 토큰 | 52,435 | 33,579 |
| 자료 처리 실패 | 0 | 22 |
| Q&A 형식 실패 | 5 | 1 |
| 오래된 값으로 답한 횟수 | 0 | 2 |

이는 동작 확인을 위한 한 번의 실험 결과이며 높은 정확도를 보장하지 않습니다.
mem0가 Q&A에서 사용한 토큰은 적지만, **기억 구축 비용까지 포함하면 총 비용은 더 큽니다.**
저장된 최종 기억은 964개이고, 변경 이력에는 ADD 967회·UPDATE 1회·DELETE 3회가
기록됐습니다. 소형 모델의 갱신 판단과 검색·답변 품질을 개선할 여지가 큽니다.
FIFO의 stale 답변이 0인 것도 모든 답이 최신이라는 뜻은 아닙니다. 정보가 없어 틀린
경우는 stale로 집계되지 않을 수 있습니다.

질문별 결과는 `results/memory_runs/qwen15b-v2_*_probes_probe_scores.csv`,
원문 응답과 실패 원인은 같은 이름의 `_trace.jsonl`에 있습니다.
자동 테스트 15개, 노트북 구조·문법 검사, 질문별 결과 14행 및 실제 토크나이저 기준
검색 문맥 예산 검사를 통과했습니다. 원본 자료·과제·채점기·실습 1 파일은 변경하지 않았습니다.
