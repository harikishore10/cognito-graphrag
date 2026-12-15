"""Compare retrieval between two evaluation runs, or between two modes of one run.

    python scripts/compare_runs.py eval/results/base.json                       # modes vs vector
    python scripts/compare_runs.py eval/results/base.json --baseline bm25
    python scripts/compare_runs.py eval/results/a.json eval/results/b.json --mode hybrid

Prints per-category differences (b minus a). Two runs are compared only if they used the
same dataset hash, corpus snapshot, k and embedding model; pass --force to print anyway.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation.report import comparability, compare_retrieval, read_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path, help="report JSON (the baseline)")
    parser.add_argument("b", type=Path, nargs="?", help="second report JSON")
    parser.add_argument("--mode", default="hybrid", help="mode compared across two runs")
    parser.add_argument("--baseline", default="vector", help="baseline mode within one run")
    parser.add_argument("--force", action="store_true", help="compare incomparable runs")
    args = parser.parse_args()

    a = read_report(args.a)
    if args.b is None:
        b, pairs = (
            a,
            [(args.baseline, mode) for mode in a["summary"]["retrieval"] if mode != args.baseline],
        )
    else:
        b = read_report(args.b)
        problems = comparability(a["run"], b["run"])
        if problems:
            print("Runs are not comparable:\n  " + "\n  ".join(problems), file=sys.stderr)
            if not args.force:
                return 1
        pairs = [(args.mode, args.mode)]

    for mode_a, mode_b in pairs:
        rows = compare_retrieval(a, b, mode_a, mode_b)
        print(f"\n### {mode_b} vs {mode_a}\n")
        if not rows:
            print("(no shared categories or metrics)")
            continue
        print("| Category | n | Metric | a | b | b - a |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(
                f"| {r['category']} | {r['n']} | {r['metric']} | {r['a']:.3f} | "
                f"{r['b']:.3f} | {r['delta']:+.3f} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
