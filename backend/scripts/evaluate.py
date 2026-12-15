"""Evaluate retrieval and answers against a running API.

    python scripts/evaluate.py --label baseline              # retrieval + answers + judge
    python scripts/evaluate.py --no-answers                  # retrieval only: no Bedrock cost
    python scripts/evaluate.py --api https://api.example.com --modes hybrid

Seed the demo corpus first (scripts/seed_demo.py). Writes eval/results/<label>.json (the
run record: metadata, per-category summary, per-question results), <label>.md and, with
answers, <label>.ragas.jsonl, and prints the tables. Compare runs with compare_runs.py.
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
from app.evaluation.dataset import DatasetValidationError, load_dataset  # noqa: E402
from app.evaluation.judge import Judge  # noqa: E402
from app.evaluation.report import (  # noqa: E402
    corpus_snapshot,
    retrieval_config,
    run_metadata,
    write_report,
)
from app.evaluation.runner import (  # noqa: E402
    MAX_DEPTH,
    MODES,
    evaluate_answers,
    evaluate_retrieval,
    markdown,
    ragas_rows,
    summarise,
    top_similarities,
)

BACKEND = Path(__file__).resolve().parents[1]
EVAL_DIR = BACKEND / "eval"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.jsonl")
    parser.add_argument(
        "--corpus-urls",
        default=str(BACKEND / "scripts" / "demo_urls.txt"),
        help="file of seeded URLs; every evidence URL must be one of them ('' to skip)",
    )
    parser.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--depth", type=int, default=MAX_DEPTH, help="results fetched per query")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--no-answers", action="store_true", help="skip /ask (no model cost)")
    parser.add_argument("--no-judge", action="store_true", help="collect answers, don't grade")
    args = parser.parse_args()

    corpus_urls = None
    if args.corpus_urls:
        lines = Path(args.corpus_urls).read_text(encoding="utf-8").splitlines()
        # Same format as seed_demo.py: one URL per line, '#' starts a comment.
        corpus_urls = [u for u in (line.split("#", 1)[0].strip() for line in lines) if u]
    try:
        dataset = load_dataset(args.dataset, corpus_urls)
    except DatasetValidationError as e:
        print(e, file=sys.stderr)
        return 2
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = set(modes) - set(MODES)
    if unknown:
        parser.error(f"unknown modes {sorted(unknown)}; choose from {MODES}")

    settings = get_settings()
    judge = None
    if not (args.no_answers or args.no_judge):
        from app.generation.llm import BedrockLLM

        judge = Judge(
            BedrockLLM(
                settings.eval_judge_model_id or settings.bedrock_model_id,
                settings.bedrock_region,
                max_tokens=1024,
                temperature=0.0,
            )
        )

    questions = list(dataset)
    with httpx.Client(base_url=args.api, timeout=120) as client:
        r = client.get("/documents")
        r.raise_for_status()
        corpus = corpus_snapshot(r.json())
        print(f"corpus: {corpus['ready_documents']} ready pages, snapshot {corpus['snapshot_id']}")
        print(f"retrieval: {len(questions)} questions x {len(modes)} modes")
        retrieval = evaluate_retrieval(client, questions, modes, args.k, args.depth)
        similarities = top_similarities(client, questions)
        answers = []
        if not args.no_answers:
            print(f"answers: {len(questions)} questions" + (" with judge" if judge else ""))
            answers = evaluate_answers(client, questions, judge, progress=lambda m: print("  " + m))

    summary = summarise(retrieval, answers, args.k, similarities)
    run = run_metadata(
        label=args.label,
        api=args.api,
        dataset=dataset.metadata(),
        corpus=corpus,
        retrieval=retrieval_config(
            settings,
            modes=modes,
            k=args.k,
            depth=args.depth,
            source="evaluation environment (must match the API's settings)",
        ),
    )
    if judge:
        run["judge"] = {
            "model": judge.llm.model_id,
            "input_tokens": judge.input_tokens,
            "output_tokens": judge.output_tokens,
        }
    table = markdown(summary)

    out = EVAL_DIR / "results"
    report = {"run": run, "summary": summary, "retrieval": retrieval, "answers": answers}
    write_report(report, out / f"{args.label}.json")
    (out / f"{args.label}.md").write_text(
        f"## Evaluation: {args.label}\n\nRun {run['run_id']}, dataset "
        f"{dataset.sha256[:12]}, corpus {corpus['snapshot_id'][:12]}\n\n{table}\n",
        encoding="utf-8",
    )
    if answers:
        with (out / f"{args.label}.ragas.jsonl").open("w", encoding="utf-8") as f:
            for row in ragas_rows(answers):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\n" + table)
    print(f"\nwritten to {out}/{args.label}.*")
    return 0


if __name__ == "__main__":
    sys.exit(main())
