"""Run the 20-question evaluation through the full LangGraph pipeline.

Usage:  python -m evaluation.run_evaluation [--label run1]

Every question's full result (route, every attempt, issues, final answer,
sources) is logged to evaluation/results/<label>_<timestamp>.json. The point
is to read those answers by hand: the validator's own "grounded" flag is not
proof of correctness (e.g. stale news presented as current can pass it).
"""

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from src import config
from src.langgraph_pipeline import build_graph, run_query

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "eval_questions.json"
RESULTS_DIR = EVAL_DIR / "results"


def summarize(records: list[dict]) -> dict:
    n = len(records)
    ok = [r for r in records if "error" not in r]
    router_hits = sum(r["route"] == r["expected_route"] for r in ok)
    retried = sum(r["attempts"] > 1 for r in ok)
    grounded = sum(bool(r["grounded"]) for r in ok)
    avg_attempts = sum(r["attempts"] for r in ok) / len(ok) if ok else 0.0
    return {
        "questions": n,
        "errors": n - len(ok),
        "router_accuracy": f"{router_hits}/{n}",
        "needed_retry": f"{retried}/{n}",
        "final_grounded": f"{grounded}/{n}",
        "average_attempts": round(avg_attempts, 2),
        "attempt_distribution": dict(sorted(Counter(r["attempts"] for r in ok).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = parser.parse_args()

    if not config.has_api_keys():
        raise SystemExit("Set GROQ_API_KEY and TAVILY_API_KEY in .env first.")

    questions = json.loads(QUESTIONS_FILE.read_text())
    graph = build_graph()
    records = []

    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['id']}: {q['question']}")
        start = time.time()
        try:
            state = run_query(q["question"], graph=graph)
            record = {
                **q,
                "route": state["route"],
                "attempts": state["attempts"],
                "grounded": state["grounded"],
                "final_answer": state["final_answer"],
                "sources": state.get("sources", []),
                "history": state.get("history", []),
            }
            print(f"    route={record['route']} attempts={record['attempts']} grounded={record['grounded']}")
        except Exception as exc:
            record = {**q, "error": f"{type(exc).__name__}: {exc}"}
            print(f"    ERROR {record['error']}")
        record["seconds"] = round(time.time() - start, 1)
        records.append(record)
        time.sleep(args.delay)

    summary = summarize(records)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(
        json.dumps(
            {"date": config.get_today_str(), "model": config.LLM_MODEL, "summary": summary, "results": records},
            indent=2,
        )
    )

    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"{k:>22}: {v}")
    print(f"\nFull log: {out}\nNow read the answers in that file by hand.")


if __name__ == "__main__":
    main()
