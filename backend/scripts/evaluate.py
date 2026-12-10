"""Evaluate retrieval and answers against a running API.

    python scripts/evaluate.py --label baseline              # retrieval + answers + judge
    python scripts/evaluate.py --no-answers                  # retrieval only: no Bedrock cost
    python scripts/evaluate.py --api https://api.example.com --modes hybrid

Seed the demo corpus first (scripts/seed_demo.py). Writes eval/results/<label>.json,
<label>.ragas.jsonl and <label>.md, and prints the tables.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.evaluation.judge import Judge  # noqa: E402
from app.evaluation.runner import (  # noqa: E402
    MODES,
    evaluate_answers,
    evaluate_retrieval,
    load_dataset,
    markdown,
    ragas_rows,
    summarise,
    top_similarities,
)

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.jsonl")
    parser.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--no-answers", action="store_true", help="skip /ask (no model cost)")
    parser.add_argument("--no-judge", action="store_true", help="collect answers, don't grade")
    args = parser.parse_args()

    items = load_dataset(args.dataset)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    judge = None
    if not (args.no_answers or args.no_judge):
        from app.generation.llm import BedrockLLM

        settings = get_settings()
        judge = Judge(
            BedrockLLM(
                settings.eval_judge_model_id or settings.bedrock_model_id,
                settings.bedrock_region,
                max_tokens=1024,
                temperature=0.0,
            )
        )

    with httpx.Client(base_url=args.api, timeout=120) as client:
        print(f"retrieval: {len(items)} questions x {len(modes)} modes")
        retrieval = evaluate_retrieval(client, items, modes, args.k)
        similarities = top_similarities(client, items)
        answers = []
        if not args.no_answers:
            print(f"answers: {len(items)} questions" + (" with judge" if judge else ""))
            answers = evaluate_answers(client, items, judge, progress=lambda m: print("  " + m))

    summary = summarise(retrieval, answers, args.k, similarities)
    if judge:
        summary["judge"] = {
            "model": judge.llm.model_id,
            "input_tokens": judge.input_tokens,
            "output_tokens": judge.output_tokens,
        }
    table = markdown(summary)

    out = EVAL_DIR / "results"
    out.mkdir(parents=True, exist_ok=True)
    report = {"label": args.label, "summary": summary, "retrieval": retrieval, "answers": answers}
    (out / f"{args.label}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (out / f"{args.label}.md").write_text(f"## Evaluation: {args.label}\n\n{table}\n")
    if answers:
        with (out / f"{args.label}.ragas.jsonl").open("w") as f:
            for row in ragas_rows(answers):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n" + table)
    print(f"\nwritten to {out}/{args.label}.*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
