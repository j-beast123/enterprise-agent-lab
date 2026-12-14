"""
Rule-based grader + scoreboard for the agent lab. No LLM judge, no network.

Prediction file (JSONL), one line per task:
    {"task_id": "T16", "answer": {"start": "2026-03-19T10:00", "end": "2026-03-19T11:00"},
     "meta": {"prompt_tokens": 1234, "completion_tokens": 210, "latency_s": 8.2, "tool_calls": 3, "steps": 4}}
`meta` is optional but needed for the cost/time columns of the scoreboard.
Memory probes use "probe_id" instead of "task_id".

Usage
    python eval/grader.py --pred results/single_qwen4b.jsonl --run-name single-4b
    python eval/grader.py --pred results/mem_probes.jsonl --probes --run-name mem-summary
    python eval/grader.py --self-test
Each run appends one row to results/scoreboard.csv (unless --no-board).
"""
import argparse, csv, json, os, re, sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ----------------------------------------------------------------- normalizers
def norm_str(x):
    if x is None:
        return ""
    s = str(x).casefold().strip()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .,;:!\"'")


def parse_num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).lower().replace(",", "").replace("usd", "").replace("$", "").replace("₹", "").strip()
    m = re.search(r"-?\d+(\.\d+)?\s*k?\b", s)
    if not m:
        return None
    t = m.group(0).replace(" ", "")
    return float(t[:-1]) * 1000 if t.endswith("k") else float(t)


def parse_date(x):
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", str(x or ""))
    return m.group(0) if m else None


def parse_dt(x):
    m = re.search(r"(\d{4}-\d{2}-\d{2})[T ](\d{1,2}):(\d{2})", str(x or ""))
    return f"{m.group(1)}T{int(m.group(2)):02d}:{m.group(3)}" if m else None


def parse_bool(x):
    if isinstance(x, bool):
        return x
    s = norm_str(x)
    if s in ("true", "yes", "y", "1"):
        return True
    if s in ("false", "no", "n", "0"):
        return False
    return None


def extract_email(x):
    m = re.search(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", str(x or ""))
    return m.group(0).lower() if m else ""


def field_match(spec, v):
    t = spec["type"]
    if t == "str":
        return norm_str(v) in {norm_str(spec["value"])} | {norm_str(a) for a in spec.get("aliases", [])}
    if t == "number":
        p = parse_num(v)
        return p is not None and abs(p - spec["value"]) <= spec.get("tol", 0)
    if t == "date":
        return parse_date(v) == spec["value"]
    if t == "datetime":
        return parse_dt(v) == spec["value"]
    if t == "bool":
        return parse_bool(v) is spec["value"]
    raise ValueError(t)


def same_value(spec_type, v, ref):
    """Does prediction v equal a stale reference value (memory probes)?"""
    return field_match({"type": spec_type, "value": ref, "aliases": []}, v)


# ----------------------------------------------------------------- graders
def first_list(ans):
    if isinstance(ans, list):
        return ans
    if isinstance(ans, dict):
        for v in ans.values():
            if isinstance(v, list):
                return v
    return []


def ids_from_list(lst):
    out = []
    for x in lst:
        if isinstance(x, dict):
            x = x.get("source_id") or x.get("id") or x.get("email_id") or x.get("item_id") or x.get("event_id")
        if x is not None:
            out.append(str(x).strip())
    return out


def g_fields(g, ans):
    ans = ans if isinstance(ans, dict) else {}
    ok = {k: field_match(spec, ans.get(k)) for k, spec in g["fields"].items()}
    return sum(ok.values()) / len(ok), {"fields": ok}


def g_set(g, ans):
    groups = [set(x.casefold() for x in grp) for grp in g["groups"]]
    neutral = set(x.casefold() for x in g.get("neutral", []))
    hit, fp, dup = set(), 0, 0
    for pid in ids_from_list(first_list(ans)):
        p = pid.casefold()
        gi = next((i for i, grp in enumerate(groups) if p in grp), None)
        if gi is None:
            if p not in neutral:
                fp += 1
        elif gi in hit:
            dup += 1  # same task listed twice -> counted as false positive
        else:
            hit.add(gi)
    tp = len(hit)
    prec = tp / (tp + fp + dup) if (tp + fp + dup) else (1.0 if not groups else 0.0)
    rec = tp / len(groups) if groups else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, {"tp": tp, "fp": fp, "dup": dup, "n_gold": len(groups)}


def g_pairs(g, ans):
    gold = {frozenset(p) for p in g["value"]}
    pred = set()
    for p in first_list(ans):
        if isinstance(p, dict):
            p = list(p.values())
        if isinstance(p, (list, tuple)) and len(p) == 2:
            pred.add(frozenset(str(x).strip().upper() for x in p))
    tp = len(gold & pred)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(gold)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, {"tp": tp, "pred": len(pred), "gold": len(gold)}


def g_checklist(g, ans):
    ans = ans if isinstance(ans, dict) else {"body": str(ans)}
    text = f"{ans.get('subject', '')}\n{ans.get('body', '')}"
    checks = {"to": extract_email(ans.get("to")) == g["to"]}
    for i, rx in enumerate(g["must_include"]):
        checks[f"include_{i}"] = re.search(rx, text, re.I) is not None
    checks["no_forbidden"] = not any(re.search(rx, text, re.I) for rx in g["must_not_include"])
    return sum(checks.values()) / len(checks), checks


def g_schedule(g, ans):
    ans = ans if isinstance(ans, dict) else {}
    P = g["persona"]
    ev = {e["event_id"]: dict(e) for e in g["effective_events"]}
    d0, d1 = g["days"]
    h0, h1 = g["work_hours"]
    now = parse_dt(g["now"])
    in_conflict = {x for pair in g["conflicts"] for x in pair}
    errors = []

    def minutes(s):
        return datetime.fromisoformat(s).timestamp() / 60

    for m in ans.get("moves") or []:
        eid = str(m.get("event_id", "")).upper()
        ns, ne = parse_dt(m.get("new_start")), parse_dt(m.get("new_end"))
        if eid not in ev:
            errors.append(f"{eid}: unknown/cancelled event"); continue
        e = ev[eid]
        if e["organizer_emp_id"] != P:
            errors.append(f"{eid}: not organized by me"); continue
        if not ns or not ne:
            errors.append(f"{eid}: bad time format"); continue
        if minutes(ne) - minutes(ns) != minutes(e["end"]) - minutes(e["start"]):
            errors.append(f"{eid}: duration changed")
        if not (d0 <= ns[:10] <= d1) or ns[:10] != ne[:10]:
            errors.append(f"{eid}: outside week")
        if ns[11:] < h0 or ne[11:] > h1:
            errors.append(f"{eid}: outside work hours")
        if ns < now:
            errors.append(f"{eid}: in the past")
        e["start"], e["end"] = ns, ne
    removed = set()
    for r in ans.get("reschedule_requests") or []:
        eid = str(r.get("event_id", "")).upper()
        if eid not in ev:
            errors.append(f"{eid}: request on unknown event"); continue
        if ev[eid]["organizer_emp_id"] == P:
            errors.append(f"{eid}: own event - move it instead of requesting")
        elif eid not in in_conflict:
            errors.append(f"{eid}: request on event that had no conflict")
        removed.add(eid)
    live = [e for k, e in ev.items() if k not in removed]
    overlaps = set()
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            if a["start"] < b["end"] and b["start"] < a["end"]:
                overlaps.add(frozenset((a["event_id"], b["event_id"])))
    gold = {frozenset(p) for p in g["conflicts"]}
    resolved = len(gold - overlaps)
    new = len(overlaps - gold)
    score = 0.0 if errors else max(0.0, (resolved - new) / len(gold))
    return score, {"errors": errors, "remaining_overlaps": [sorted(o) for o in overlaps]}


def g_state(g, ans, state=None):
    """Action tasks: grade the FINAL calendar (state["calendar"]: list of events), not the text answer."""
    cal = {e.get("event_id"): e for e in ((state or {}).get("calendar") or [])}
    if not cal:
        return 0.0, {"error": "no calendar state in prediction row (state.calendar)"}
    checks = {}
    for x in g["expect"]:
        e = cal.get(x["event_id"], {})
        ok = True
        if "start" in x:
            ok = parse_dt(e.get("start")) == x["start"] and parse_dt(e.get("end")) == x["end"]
        if "status" in x:
            ok = ok and norm_str(e.get("status")) in (x["status"], "canceled" if x["status"] == "cancelled" else x["status"])
        checks[x["event_id"]] = ok
    untouched = True
    for eid, (s0, e0, st0) in g["original"].items():
        if eid in g["may_change"]:
            continue
        e = cal.get(eid)
        if not e or parse_dt(e.get("start")) != s0 or parse_dt(e.get("end")) != e0 or e.get("status") != st0:
            untouched = False
    checks["others_untouched"] = untouched
    new = [e for k, e in cal.items() if k not in g["original"]]
    checks["no_extra_events"] = len(new) <= g["max_new_events"]
    for i, n in enumerate(g["new_events"]):
        def match(e):
            s, en = parse_dt(e.get("start")) or "", parse_dt(e.get("end")) or ""
            return (s == f"{n['date']}T{n['start']}" and en == f"{n['date']}T{n['end']}"
                    and all(w in str(e.get("title", "")).lower() for w in n["title_all"])
                    and n["attendee"] in (e.get("attendee_emp_ids") or []))
        checks[f"new_event_{i}"] = any(match(e) for e in new)
    return sum(checks.values()) / len(checks), checks


GRADERS = {"fields": g_fields, "set": g_set, "pairs": g_pairs, "checklist": g_checklist, "schedule": g_schedule}


def grade_one(gold, ans, state=None):
    g = gold["grading"]
    try:
        if g["type"] == "state":
            return g_state(g, ans, state)
        return GRADERS[g["type"]](g, ans)
    except Exception as e:  # malformed answers never crash the run
        return 0.0, {"grader_error": repr(e)}


def stale_hits(gold, ans):
    """Memory probes: count fields where the answer equals an outdated value."""
    n = 0
    ans = ans if isinstance(ans, dict) else {}
    for k, refs in gold.get("stale", {}).items():
        t = gold["grading"]["fields"][k]["type"]
        if any(same_value(t, ans.get(k), r) for r in refs):
            n += 1
    return n


# ----------------------------------------------------------------- runner
def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_gold(name):
    """eval/gold/<name> in the TA repo; packed eval/gold.pack in the student release (not human-readable)."""
    p = os.path.join(HERE, "gold", name)
    if os.path.exists(p):
        return load_jsonl(p)
    import base64, zlib
    pack = json.loads(zlib.decompress(base64.b64decode(open(os.path.join(HERE, "gold.pack")).read())))
    return pack[name]


def evaluate(pred_rows, gold_rows, key):
    pred = {r[key]: r for r in pred_rows}
    rows = []
    for g in gold_rows:
        p = pred.get(g[key])
        ans = p.get("answer") if p else None
        score, detail = grade_one(g, ans, p.get("state")) if p else (0.0, {"missing": True})
        meta = (p or {}).get("meta", {}) or {}
        rows.append({
            key: g[key], "level": g.get("level", ""), "score": round(score, 4), "success": int(score >= 0.9999),
            "stale": stale_hits(g, ans) if key == "probe_id" and p else 0,
            "prompt_tokens": meta.get("prompt_tokens", 0) or 0, "completion_tokens": meta.get("completion_tokens", 0) or 0,
            "latency_s": meta.get("latency_s", 0) or 0, "tool_calls": meta.get("tool_calls", 0) or 0,
            "steps": meta.get("steps", 0) or 0, "llm_calls": meta.get("llm_calls", 0) or 0,
            "cost_4b_eq": meta.get("cost_4b_eq", 0) or 0, "cache_hits": meta.get("cache_hits", 0) or 0,
            "tokens_saved": meta.get("tokens_saved", 0) or 0, "detail": json.dumps(detail, ensure_ascii=False),
        })
    return rows


def summarize(rows, key):
    n = len(rows)
    s = {"n": n,
         "success_rate": round(sum(r["success"] for r in rows) / n, 4),
         "mean_score": round(sum(r["score"] for r in rows) / n, 4),
         "total_tokens": int(sum(r["prompt_tokens"] + r["completion_tokens"] for r in rows)),
         "total_time_s": round(sum(r["latency_s"] for r in rows), 1),
         "tool_calls": int(sum(r["tool_calls"] for r in rows)),
         "llm_calls": int(sum(r["llm_calls"] for r in rows)),
         "cost_4b_eq": int(sum(r["cost_4b_eq"] for r in rows)),
         "cache_hits": int(sum(r["cache_hits"] for r in rows)),
         "tokens_saved": int(sum(r["tokens_saved"] for r in rows))}
    if key == "task_id":
        for lv in (1, 2, 3):
            sub = [r for r in rows if r["level"] == lv]
            if sub:
                s[f"L{lv}_success"] = round(sum(r["success"] for r in sub) / len(sub), 4)
    else:
        s["stale_answers"] = int(sum(r["stale"] for r in rows))
    return s


def audit_memory(entries, gold_rows):
    """Method 2: inspect the memory store itself (no QA). entries: list of str or {"text": ...}.
    covered: every `current` pattern is found in some entry about the topic.
    stale:   some entry about the topic states an outdated value without the current one."""
    texts = [e["text"] if isinstance(e, dict) else str(e) for e in entries]
    F = re.I | re.S
    rows = []
    for g in gold_rows:
        a = g.get("audit")
        if not a:
            continue
        topical = [t for t in texts if re.search(a["topic"], t, F)]
        covered = all(any(re.search(c, t, F) for t in topical) for c in a["current"])
        stale = any(re.search(s, t, F) and not any(re.search(c, t, F) for c in a["current"])
                    for t in topical for s in a["stale"])
        rows.append({"probe_id": g["probe_id"], "covered": int(covered), "stale": int(stale), "n_topical": len(topical)})
    n = len(rows)
    summary = {"n": n, "coverage": round(sum(r["covered"] for r in rows) / n, 4),
               "stale_rate": round(sum(r["stale"] for r in rows) / n, 4),
               "memory_entries": len(texts), "memory_tokens_approx": sum(len(t) // 4 for t in texts)}
    return rows, summary


BOARD_COLS = ["run", "kind", "n", "success_rate", "mean_score", "L1_success", "L2_success", "L3_success", "stale_answers",
              "total_tokens", "cost_4b_eq", "total_time_s", "tool_calls", "llm_calls", "cache_hits", "tokens_saved",
              "ingest_llm_calls", "ingest_tokens", "ingest_time_s"]


def board_add(path, row):
    """Rewrite the scoreboard with a fixed header; a row with the same (run, kind) is replaced."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            data = list(csv.reader(f))
        if data:
            head = data[0]
            rows = [dict(zip(head, r)) for r in data[1:] if r]
    rows = [r for r in rows if (r.get("run"), r.get("kind")) != (row["run"], row["kind"])] + [row]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BOARD_COLS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)


def oracle_state(g):
    gr = g["grading"]
    cal = [{"event_id": k, "start": v[0], "end": v[1], "status": v[2]} for k, v in gr["original"].items()]
    for x in gr["expect"]:
        e = next(c for c in cal if c["event_id"] == x["event_id"])
        e.update({k: x[k] for k in ("start", "end", "status") if k in x})
    for i, n in enumerate(gr["new_events"]):
        cal.append({"event_id": f"EV-N{i+1}", "title": " ".join(n["title_all"]), "start": f"{n['date']}T{n['start']}",
                    "end": f"{n['date']}T{n['end']}", "attendee_emp_ids": [n["attendee"]], "status": "confirmed"})
    return {"calendar": cal}


def oracle_answer(g):
    gr = g["grading"]
    t = gr["type"]
    if t == "fields":
        return {k: v["value"] for k, v in gr["fields"].items()}
    if t == "set":
        return {"items": [{"source_id": grp[0]} for grp in gr["groups"]]}
    if t == "pairs":
        return {"conflicts": gr["value"]}
    if t == "schedule":
        return gr["example_solution"]
    if t == "state":
        return {"done": True}
    if t == "checklist":
        return {"to": gr["to"], "subject": "Re", "body": "Approved. Confirmed Thursday 19th 10:00 AM. USD 45,000: prizes / infrastructure. Friday 20th."}
    raise ValueError(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred")
    ap.add_argument("--probes", action="store_true", help="grade memory probes instead of tasks")
    ap.add_argument("--gold")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--board", default=os.path.join(ROOT, "results", "scoreboard.csv"))
    ap.add_argument("--no-board", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--actions", action="store_true", help="grade action tasks (final calendar state)")
    ap.add_argument("--audit", help="memory dump JSON (list of str or {text}) -> coverage / stale rate")
    a = ap.parse_args()

    if a.audit:
        rows, s = audit_memory(json.load(open(a.audit)), load_gold("memory_gold.jsonl"))
        for r in rows:
            print(f"  {r['probe_id']} covered={r['covered']} stale={r['stale']} topical_entries={r['n_topical']}")
        print(json.dumps(s, indent=1))
        if not a.no_board:
            board_add(a.board, {"run": a.run_name or os.path.basename(a.audit), "kind": "audit", "n": s["n"],
                                "success_rate": s["coverage"], "stale_answers": s["stale_rate"],
                                "total_tokens": s["memory_tokens_approx"]})
        return

    key = "probe_id" if a.probes else "task_id"
    gold = load_jsonl(a.gold) if a.gold else load_gold(
        "memory_gold.jsonl" if a.probes else "actions_gold.jsonl" if a.actions else "tasks_gold.jsonl")

    if a.self_test:
        for k, gp in (("task_id", "tasks_gold.jsonl"), ("probe_id", "memory_gold.jsonl"), ("task_id", "actions_gold.jsonl")):
            gl = load_gold(gp)
            rows = evaluate([{k: g[k], "answer": oracle_answer(g),
                              **({"state": oracle_state(g)} if g["grading"]["type"] == "state" else {})} for g in gl], gl, k)
            bad = [(r[k], r["detail"]) for r in rows if not r["success"]]
            print(f"[self-test] {gp}: oracle success {summarize(rows, k)['success_rate']:.0%}", "OK" if not bad else bad)
        return

    rows = evaluate(load_jsonl(a.pred), gold, key)
    s = summarize(rows, key)
    ing = re.sub(r"(_probes)?\.jsonl$", "_ingest.json", a.pred)
    if a.probes and os.path.exists(ing):  # memory build cost belongs to the memory trade-off
        im = json.load(open(ing)).get("ingest_meta", {})
        s["ingest_llm_calls"] = im.get("llm_calls", 0)
        s["ingest_tokens"] = im.get("prompt_tokens", 0) + im.get("completion_tokens", 0)
        s["ingest_time_s"] = im.get("latency_s", 0)
    out_csv = os.path.splitext(a.pred)[0] + ("_probe_scores.csv" if a.probes else "_scores.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(s, indent=1))
    print(f"per-item scores -> {out_csv}")
    if not a.no_board:
        os.makedirs(os.path.dirname(a.board), exist_ok=True)
        kind = "probes" if a.probes else "actions" if a.actions else "tasks"
        board_add(a.board, {"run": a.run_name or os.path.basename(a.pred), "kind": kind, **s})
        print(f"scoreboard updated: {a.board}")


if __name__ == "__main__":
    main()
