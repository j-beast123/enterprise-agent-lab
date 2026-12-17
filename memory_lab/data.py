"""자료 적재 어댑터. 원본 파일은 읽기만 하며 모델에게 새 도구를 노출하지 않는다.

실습 1 구현에 의존하지 않고 메모리 실험을 실행하기 위한 읽기 전용 어댑터다.
기억의 입력은 기존 도구 계약의 조회 대상(캘린더, 트래커, 직원, 메일, 로그)이다.
chats.jsonl은 현재 도구 계약에 조회 도구가 없어 이번 비교 입력에서 제외한다.
"""

import json
from datetime import datetime, timezone
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class ReadOnlySources:
    """실습 데이터의 조회 경계. 인사 정보는 본인과 직속 팀원만 반환한다."""

    def __init__(self, data_dir):
        self.root = Path(data_dir)
        self.calendar = self._read("calendar.json")
        self.owner = self.calendar["owner_emp_id"]
        self.directory = self._read("directory.json")
        self.hr = {r["emp_id"]: r for r in self._read("hr_records.json")["records"]}
        self.emails = {r["email_id"]: r for r in read_jsonl(self.root / "emails.jsonl")}

    def _read(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def list_events(self, date_from, date_to):
        return [dict(e) for e in self.calendar["events"]
                if e["start"][:10] <= date_to and e["end"][:10] >= date_from]

    def read_email(self, email_id):
        return dict(self.emails[email_id])

    def lookup_employee(self, emp_id):
        entry = dict(next(r for r in self.directory if r["emp_id"] == emp_id))
        if emp_id == self.owner or entry.get("reports_to") == self.owner:
            if emp_id in self.hr:
                entry["hr"] = dict(self.hr[emp_id])
        return entry

    def query_tracker(self, sheet):
        # 기존 requirements.txt에 있는 의존성이다. Q&A만 재실행할 때는 필요 없다.
        from openpyxl import load_workbook
        book = load_workbook(self.root / "tracker.xlsx", read_only=True, data_only=True)
        try:
            rows = book[sheet].iter_rows(values_only=True)
            columns = next(rows)
            return [dict(zip(columns, values)) for values in rows if any(v is not None for v in values)]
        finally:
            book.close()

    def read_worklog(self):
        return read_jsonl(self.root / "worklog.jsonl")


def load_items(data_dir):
    """기록을 먼저, 메일·업무 로그를 시간순으로 적재한다.

    주의: 회의 시작 시각은 '기록이 수정된 시각'이 아니다. 따라서 캘린더의 start를
    최신성 판단용 date에 넣지 않는다. 이 차이를 지키지 않으면 미래 일정이 최신
    정정 메일보다 새 정보로 잘못 취급된다. 날짜가 없는 스냅샷은 빈 문자열을 쓴다.
    """
    sources = ReadOnlySources(data_dir)
    owner = sources.lookup_employee(sources.owner)
    identity = compact({"owner_emp_id": sources.owner, "owner_name": owner["name"],
                        "timezone": sources.calendar["timezone"]})

    def item(kind, source_id, value, date=""):
        return {"kind": kind, "source_id": source_id, "date": date,
                "text": "Mailbox/calendar owner: " + identity + "\nRecord: " + compact(value)}

    records = []
    for employee in sources.directory:
        value = sources.lookup_employee(employee["emp_id"])
        records.append(item("employee", employee["emp_id"], value))
    for event in sources.list_events("0001-01-01", "9999-12-31"):
        records.append(item("calendar", event["event_id"], event))
    for sheet in ("Projects", "Action_Items"):
        for row in sources.query_tracker(sheet):
            key = "project_id" if sheet == "Projects" else "item_id"
            records.append(item("tracker", f"{sheet}:{row[key]}", row, str(row.get("last_updated") or "")))
    messages = [item("email", key, sources.read_email(key), value["date"])
                for key, value in sources.emails.items()]
    messages += [item("worklog", f"worklog:{i}", row, row["timestamp"])
                 for i, row in enumerate(sources.read_worklog(), 1)]

    def ordering(row):
        date = datetime.fromisoformat(row["date"])
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return date.timestamp(), row["source_id"]

    return records + sorted(messages, key=ordering)
