# 실습 2. Memory & Token-Efficient Architecture (약 35분)

## 목표
메일 124건과 트래커, 캘린더 기록을 합치면 약 27,000 토큰입니다. 모델 컨텍스트(8,192)에 다 들어가지 않습니다.
세 가지 메모리를 만들어 **정확도와 토큰 사용량의 trade-off**를 측정합니다.

| 방식 | 핵심 아이디어 | 메모리 유형 |
|---|---|---|
| **FIFO** | 최근 항목만 토큰 예산 안에서 유지 (LLM 호출 없음) | working memory |
| **mem0 방식** | 항목마다 사실을 추출하고, 비슷한 기존 기억을 찾아 **ADD / UPDATE / DELETE / NONE**을 즉시 판단 | semantic memory + 변경 이력(episodic) |
| **LightMem 방식** | ① 인사말 등을 규칙으로 압축 → ② **스레드 단위로 묶어 한 번만 추출** → ③ 다 넣은 뒤 **몰아서 통합 (sleep-time)** | semantic memory, 일괄 처리 |

mem0와 LightMem 라이브러리는 쓰지 않습니다. 아이디어만 가져와서 직접 구현합니다.
(mem0 2.x는 추가(ADD)만 하는 방식이고 추출 프롬프트가 약 8,400 토큰이라 소형 모델에 맞지 않습니다.)

## 단계
1. **실패 체험** (5분): 메일 전체를 프롬프트에 넣어보세요. `ContextOverflow`가 나는 것을 확인합니다.
2. **FIFO** (5분): 토큰 예산 3,000으로 구현합니다.
3. **mem0 방식 또는 LightMem 방식 중 하나 구현** (15분). 나머지 하나는 조교가 미리 돌려둔 결과로 비교합니다.
   - 공통 인터페이스: `ingest(items)`, `context(query, budget)`, `dump()`
   - 입력 순서: 기록(캘린더, 트래커, HR)을 먼저 넣고, 그 다음 메시지(메일, 업무 로그)를 날짜순으로 넣습니다. 이 순서도 설계 선택입니다.
4. **평가** (10분)
   - 평가 1 (probe QA): 원본 데이터 도구 없이, 메모리에서 꺼낸 내용만 보고 `tasks/memory_probes.jsonl`에 답합니다.
   - 평가 2 (audit): `dump()` 결과를 저장해서 메모리 저장소를 직접 검사합니다.
   ```bash
   python eval/grader.py --pred results/mem_x_probes.jsonl --probes --run-name mem-x
   python eval/grader.py --audit results/mem_x_dump.json --run-name mem-x
   ```
   - 메모리를 붙인 에이전트로 과제 30개도 다시 돌려서 실습 1 결과와 비교합니다.

## 점수판에서 볼 것
- 메모리를 만드는 데 든 비용: LLM 호출 수, 토큰 (`*_ingest.json`)
- probe 정답률과 **stale 답변 수** (옛날 값으로 답한 횟수)
- audit의 **coverage**(현재 사실이 저장된 비율)와 **stale_rate**(옛날 값만 남은 비율)
- 과제 성공률, 과제당 토큰

## 분석 질문 (제출)
1. 세 방식의 "메모리 구축 토큰 대비 probe 정답률"을 한 그래프에 찍어보세요. 어느 방식이 가장 효율적인가요?
2. audit에서는 저장돼 있는데(covered) probe에서는 틀린 문항이 있나요? 반대 경우는요? 각각 원인은 **저장** 문제인가요, **검색** 문제인가요?
3. 회의가 두 번 바뀐 Hackathon Budget Sync(MP03)는 각 방식에서 어떻게 저장됐나요? `dump`를 직접 열어 확인해 보세요.
4. LightMem 방식에서 스레드로 묶기만 했을 때와 통합(consolidation)까지 했을 때의 차이는 무엇인가요? 통합 단계는 어떤 종류의 함정을 해결하나요?
5. 1.5B 모델로 메모리를 만들면 무엇이 먼저 무너지나요? (JSON 파싱 오류, UPDATE 판단 오류, 사실 누락 등)
