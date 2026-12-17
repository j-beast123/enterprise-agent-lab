"""사용법: python -m memory_lab questions / run / compare"""

import argparse
import csv
from pathlib import Path

from .data import read_jsonl
from .runner import ROOT, grade, load_local_model, run_experiment


def main():
    parser = argparse.ArgumentParser(description="실습 2 FIFO / mem0 메모리 Q&A")
    commands = parser.add_subparsers(dest="command", required=True)
    questions = commands.add_parser("questions", help="모델 없이 평가 질문과 답변 형식 보기")
    questions.add_argument("--questions", type=Path, default=ROOT / "tasks/memory_probes.jsonl")
    run = commands.add_parser("run", help="메모리 구축 및 Q&A 실행")
    run.add_argument("--method", choices=["fifo", "mem0", "both"], default="both")
    run.add_argument("--model", required=True, help="미리 준비한 로컬 모델 경로 또는 캐시된 모델 ID")
    run.add_argument("--run-name", required=True)
    run.add_argument("--output-dir", type=Path, default=ROOT / "results/memory_runs")
    run.add_argument("--stage", choices=["all", "build", "qa"], default="all")
    run.add_argument("--budget", type=int, default=3000)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--max-context", type=int, default=8192)
    run.add_argument("--max-new-tokens", type=int, default=768)
    run.add_argument("--questions", type=Path)
    run.add_argument("--limit-items", type=int, help="동작 점검용: 입력 일부만 사용. 정식 비교에는 지정하지 않음")
    run.add_argument("--limit-probes", type=int, help="동작 점검용: 질문 일부만 사용")
    run.add_argument("--grade", action="store_true", help="실행 뒤 공식 probe 채점 + 메모리 audit")
    compare = commands.add_parser("compare", help="기존 점수판에서 비교 지표 출력")
    compare.add_argument("--board", type=Path, default=ROOT / "results/memory_runs/scoreboard.csv")
    args = parser.parse_args()
    if args.command == "questions":
        import json
        for row in read_jsonl(args.questions):
            print(f"{row['probe_id']}: {row['question']}\n  답변 형식: {json.dumps(row['answer_format'], ensure_ascii=False)}")
        return
    if args.command == "compare":
        with args.board.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        columns = ["run", "kind", "success_rate", "stale_answers", "total_tokens", "ingest_tokens", "ingest_llm_calls"]
        print("\t".join(columns))
        for row in rows:
            print("\t".join(row.get(key, "") for key in columns))
        return
    if args.grade and (args.stage == "build" or args.limit_items or args.limit_probes or
                       (args.questions and args.questions.resolve() != (ROOT / "tasks/memory_probes.jsonl").resolve())):
        parser.error("--grade는 전체 입력·공식 질문 14개의 완전한 Q&A 실행에만 사용하세요.")
    methods = ["fifo", "mem0"] if args.method == "both" else [args.method]
    if args.grade and args.stage == "qa":
        import json
        for method in methods:
            name = f"{args.run_name}_{method}" if args.method == "both" else args.run_name
            manifest = json.loads((args.output_dir / f"{name}_run.json").read_text())
            if manifest.get("limit_items"):
                parser.error("일부 자료로 만든 메모리는 공식 비교 채점에 사용할 수 없습니다.")
    llm = load_local_model(args.model, args.max_context, args.seed)
    for method in methods:
        name = f"{args.run_name}_{method}" if args.method == "both" else args.run_name
        paths = run_experiment(llm, method, name, args.output_dir, budget=args.budget,
                               seed=args.seed, stage=args.stage, questions=args.questions,
                               limit_items=args.limit_items, limit_probes=args.limit_probes,
                               max_new_tokens=args.max_new_tokens)
        if args.grade:
            grade(paths, name)
        print("결과:", paths["run"])


if __name__ == "__main__":
    main()
