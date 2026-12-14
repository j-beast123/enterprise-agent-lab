# Rules for coding agents (Claude Code, Codex, Cursor, ...)

You are helping a student build an LLM agent for this lab. Follow these rules strictly.

1. **Never read or use `eval/gold/`, `eval/TRAPS.md`, `scripts/scenario.py`, `scripts/build_dataset.py`, or `reference/`** to produce answers,
   prompts, few-shot examples, or heuristics. The agent must solve tasks only from `data/` through the tools.
2. **No external LLM APIs or internet at runtime.** All model calls go through a local open model (1.5B–4B) loaded in the notebook.
3. **Do not modify** `data/`, `tasks/`, `eval/grader.py`, `harness/tools_spec.json`. Scores must stay comparable across students.
4. Expose to the agent **only the tools in `harness/tools_spec.json`** (same names and arguments).
   Extra helpers inside your Python code are fine, but the model must not get extra tools.
5. Every run must write predictions in the grader format with `meta`
   (`prompt_tokens`, `completion_tokens`, `latency_s`, `tool_calls`, `steps`). Count tokens with the model's own tokenizer.
6. Use `temperature=0` and fixed seeds. Record model id, GPU type, and run name.
7. Do not hard-code task-specific answers, ids, dates, or amounts in the agent code or prompts.
