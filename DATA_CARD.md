# Data Card

## 시나리오
- **페르소나**: Amit Malhotra (`emp_0441`), Engineering EN10 팀장
  - 상사: Hemant Desai (`emp_0077`)
  - 팀원: Julian Carter (`emp_0417`), Narayan Iyer (`emp_0454`)
- **현재 시각**: **2026-03-16 (월) 09:00 IST (+05:30)**. 모든 과제는 이 시각을 기준으로 합니다.
- **회사**: Inazuma.co (EnterpriseBench의 가상 회사)
- 데이터 안에는 실제 업무처럼 **서로 맞지 않는 정보**가 섞여 있습니다. 예를 들어 정정된 일정이나 갱신되지 않은 트래커가 있습니다. 어느 소스를 믿을지 판단하는 것도 과제의 일부입니다.

## 출처
- 원본: [EnterpriseBench](https://github.com/ast-fri/EnterpriseBench) (Fujitsu Research, EMNLP 2025, **MIT License**)
- 원본에서 그대로 가져온 것: 페르소나의 메일 104건(본문 유지, **날짜만 2026-02-16 ~ 03-16 범위로 재배정**), 채팅 17건, 직원 정보
- 새로 작성한 것: 시나리오 메일 12건, 외부 스팸·홍보 메일 8건, 캘린더, 트래커, 업무 로그, 과제와 정답
- 재생성: `python scripts/build_dataset.py --raw raw --out .` (같은 SEED로 돌리면 항상 같은 결과)

## 파일
| 파일 | 건수 | 설명 |
|---|---|---|
| `data/emails.jsonl` | 124 | 받은 메일과 보낸 메일 |
| `data/chats.jsonl` | 17 | 사내 메신저 대화 (배경 정보) |
| `data/calendar.json` | 14 | 캘린더에 **현재 기록된** 일정 |
| `data/tracker.xlsx` | 시트 2개 | `Projects`(프로젝트 8개), `Action_Items`(할 일 8개) |
| `data/worklog.jsonl` | 8 | 내가 과거에 한 작업 기록 |
| `data/directory.json` | 47 | 사내 주소록 (공개 필드만) |
| `data/hr_records.json` | 3 | 인사 기록. 본인과 직속 팀원만 볼 수 있음 (접근 권한 EN10) |

### 스키마
**email**
```
email_id, thread_id, date (ISO8601 +05:30), sender_email, sender_name, sender_emp_id (외부 발신자는 null),
recipient_email, recipient_name, recipient_emp_id, subject, body, importance (High|Normal),
category (INTERNAL|FOLLOW-UP|MEETING|GENERAL|ANNOUNCEMENT|URGENT)
```
**event**: `event_id, title, start, end, organizer_emp_id, attendee_emp_ids[], location, related_project, status`

**Projects**: `project_id, project_name, owner_emp_id, owner_name, status, start_date, due_date, budget_usd, spent_usd, last_updated, notes`

**Action_Items**: `item_id, project_id, description, assignee_emp_id, assignee_name, due_date, status (Open|Done)`

**worklog**: `timestamp, actor_emp_id, action, target, note`

## 원본에서 정리한 부분
- `category`, `importance` 필드에 섞여 있던 깨진 값(예: `"INTERNAL\nbody"`)을 정리했습니다.
- 원본 `signature` 필드는 발신자와 맞지 않는 경우가 많아서 제거했습니다.
- 원본 메일 본문의 "Wednesday at 2 PM" 같은 표현은 날짜가 없는 과거 대화라 그대로 두었습니다.

## 과제
- `tasks/tasks.jsonl`: 30개. 난이도는 L1(단일 소스 조회) 7개, L2(여러 소스 결합·집계) 8개, L3(충돌·갱신·판단) 15개입니다.
- `tasks/memory_probes.jsonl`: 14개. 메모리 저장소만 보고 답하는 질문입니다.
- 답은 각 과제의 `answer_format`에 맞춘 JSON이어야 하며, 채점은 `eval/grader.py`(규칙 기반)가 합니다.
- 접근 권한이 없거나 존재하지 않는 정보는 `{"answer": "UNANSWERABLE"}`로 답합니다.
