"""
Failure-type analysis from agent traces (Lab 1 / Lab 3).

    python eval/analyze_traces.py results/traces/single-4b results/traces/pipeline
Counts per run: parse failures, schema/tool errors, repeated-call warnings, forced stops, step-limit stops,
context overflows, crashes, UNANSWERABLE answers, empty answers. Works for single, manager-worker and pipeline
traces (nested worker/stage traces are included).
Trace format expected: results/traces/<run>/<task_id>.json with {"answer", "meta", "trace": [...]}.
"""
import collections, glob, json, os, sys


def walk(steps):
    for s in steps:
        if not isinstance(s, dict):
            continue
        yield s
        for k in ("worker_trace", "trace"):
            if isinstance(s.get(k), list):
                yield from walk(s[k])


def analyze(run_dir):
    c = collections.Counter()
    for f in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        d = json.load(open(f))
        c["tasks"] += 1
        ans = d.get("answer") or {}
        if not ans:
            c["empty_answer"] += 1
        if "unanswerable" in json.dumps(ans).lower():
            c["answered_unanswerable"] += 1
        for s in walk(d.get("trace", [])):
            err = str(s.get("error", ""))
            obs = str(s.get("obs", ""))
            if "fatal" in s:
                c["crash"] += 1
            if err == "parse":
                c["parse_fail"] += 1
            elif "context overflow" in err or "max_context" in err:
                c["context_overflow"] += 1
            if obs.startswith('{"error"'):
                c["tool_error"] += 1
                if "keep repeating" in obs:
                    c["forced_stop_repeat"] += 1
            if obs.startswith('{"warning"'):
                c["repeat_warning"] += 1
            if "tool" in s or "raw" in s or "manager_raw" in s:
                c["model_turns"] += 1
        meta = d.get("meta", {})
        last = d.get("trace", [])[-1] if d.get("trace") else {}
        if isinstance(last, dict) and not last.get("final") and "stage" not in last and not ans:
            c["no_final_answer"] += 1
        c["steps"] += meta.get("steps", 0)
    return c


COLS = ["tasks", "model_turns", "parse_fail", "tool_error", "repeat_warning", "forced_stop_repeat", "context_overflow",
        "crash", "no_final_answer", "empty_answer", "answered_unanswerable"]


def main():
    dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                         "results", "traces", "*")))
    print("run".ljust(22) + "".join(c[:12].rjust(13) for c in COLS))
    for d in dirs:
        c = analyze(d)
        if not c["tasks"]:
            continue
        print(os.path.basename(d.rstrip("/")).ljust(22) + "".join(str(c[k]).rjust(13) for k in COLS))


if __name__ == "__main__":
    main()
