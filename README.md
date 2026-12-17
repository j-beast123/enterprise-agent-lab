# Enterprise Agent Lab: Tool, Memory, Multi-Agent

## Colab에서 나만의 AI 업무 기억 만들기

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/j-beast123/enterprise-agent-lab/blob/colab-memory-workshop/notebooks/lab2_memory_workshop.ipynb)

**원본 자료 받기 → 자료·질문 둘러보기 → 기억 설계 → 기억 만들기 → Q&A 비교 → 작품 내려받기**

[탐색형 워크북](notebooks/lab2_memory_workshop.ipynb)은 긴 코드를 작성하지 않고 기억의 우선순위,
갱신 지침과 검색 방식을 바꾸며 실험합니다. 데이터와 코드는 GitHub에서, 모델은 준비 셀에서
내려받습니다. 빈 기억에서 시작하며 사전 계산된 답변은 사용하지 않습니다.
완성한 결과는 HTML 작품 카드와 ZIP으로 저장할 수 있습니다.

[진행 안내](labs/lab2_workshop.md) · [코드 빈칸 3개를 채우는 확장 실습](notebooks/lab2_memory_student.ipynb)

메일 124건, 프로젝트 트래커(xlsx), 캘린더가 쌓인 팀장 한 명의 월요일 아침입니다.
로컬 소형 모델(1.5B–4B)로 에이전트를 만들어 **오늘 할 일, 일정 조정안, 답장 초안**을 만들고,
같은 점수판으로 설계 변경의 효과를 비교합니다.

데이터는 [EnterpriseBench](https://github.com/ast-fri/EnterpriseBench)(MIT)의 시뮬레이션 메일을 바탕으로 만들었습니다.
데이터 형식은 [DATA_CARD.md](DATA_CARD.md)를 보세요.

## 시작하기
1. Colab에서 `notebooks/starter_colab.ipynb`를 엽니다 (런타임: **T4 GPU**).
2. 코딩 에이전트를 쓴다면 먼저 [AGENTS.md](AGENTS.md)의 규칙을 읽게 하세요.
3. 실습 안내: [실습 1](labs/lab1_tool_harness.md) · [실습 2](labs/lab2_memory.md) · [실습 3](labs/lab3_multi_agent.md)

실습 2의 FIFO·mem0 방식 메모리 및 Q&A 실행 코드는 `memory_lab/`에 있습니다.
[학생용 빈칸 노트북](notebooks/lab2_memory_student.ipynb)에서 핵심 정책 3개를 작성하세요.
[완성 구현 실행 노트북](notebooks/lab2_memory.ipynb)을 참고하거나
`python -m memory_lab questions`로 평가 질문 14개를 확인하세요.
LightMem은 이번 구현에 포함하지 않습니다.

## 구성
```
data/            메일, 채팅, 캘린더, 트래커(xlsx), 업무 로그, 주소록, 인사 기록
tasks/           tasks.jsonl (30개, L1/L2/L3), tasks_actions.jsonl (일정 등록 3개), memory_probes.jsonl (14개)
harness/         tools_spec.json (도구 규약), llm.py (모델 래퍼: 토큰·시간·비용 측정, 수정 금지)
eval/            grader.py (채점기 + 점수판), analyze_traces.py (실패 유형 집계)
labs/            실습 안내문
notebooks/       Colab 시작 노트북
results/precomputed/  조교가 미리 돌린 점수판
```

## 채점
```bash
python eval/grader.py --pred results/<run>.jsonl --run-name <run>                 # 과제 30개
python eval/grader.py --pred results/<run>.jsonl --actions --run-name <run>       # 일정 등록 과제 (캘린더 최종 상태)
python eval/grader.py --pred results/<run>_probes.jsonl --probes --run-name <run> # 메모리 질문
python eval/grader.py --audit results/<run>_dump.json --run-name <run>            # 메모리 저장소 검사
python eval/analyze_traces.py results/traces/<run>                                # 실패 유형
```
예측 파일 형식 (한 줄에 과제 하나):
```jsonl
{"task_id": "T16", "answer": {"start": "2026-03-19T10:00", "end": "2026-03-19T11:00"}, "meta": {...LocalLLM Meter의 m.meta()...}}
```
일정 등록 과제는 `"state": {"calendar": [...최종 캘린더...]}`도 함께 기록합니다.
점수판(`results/scoreboard.csv`)에는 성공률, 난이도별 성공률, 토큰, 4B 환산 비용, 시간, 도구 호출 수, LLM 호출 수가 쌓입니다.

## 라이선스
코드: MIT (`LICENSE`). 원본 데이터: EnterpriseBench (ast-fri), MIT (`NOTICE`).
