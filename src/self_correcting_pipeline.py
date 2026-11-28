"""Plain-Python version of the self-correcting loop.

Built before the LangGraph version to verify the retry logic in isolation.
The LangGraph pipeline (langgraph_pipeline.py) is the one used by the UI and
the evaluation.
"""

from src import config
from src.agents import failure_message, get_default_agents


def run_pipeline(question: str, agents: dict | None = None, max_retries: int = config.MAX_RETRIES) -> dict:
    a = agents or get_default_agents()
    route = a["route"](question)
    search_query = question
    background_context = a["format_background"](a["retrieve"](question))
    search_context = ""
    issues: list[str] = []
    history = []

    for attempt in range(1, max_retries + 2):
        if route == "LIVE":
            if attempt > 1:
                search_query = a["rewrite"](question, search_query, issues)
            search_context = a["format_search"](a["live_search"](search_query))

        answer = a["synthesize"](
            question, search_context, background_context, issues if attempt > 1 else None
        )
        verdict = a["validate"](question, answer, search_context, background_context)
        issues = verdict["issues"]
        history.append(
            {
                "attempt": attempt,
                "search_query": search_query if route == "LIVE" else None,
                "answer": answer,
                "grounded": verdict["grounded"],
                "issues": issues,
            }
        )
        if verdict["grounded"]:
            return {
                "question": question,
                "route": route,
                "final_answer": answer,
                "grounded": True,
                "attempts": attempt,
                "history": history,
            }

    return {
        "question": question,
        "route": route,
        "final_answer": failure_message(issues),
        "grounded": False,
        "attempts": len(history),
        "history": history,
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the latest news about interest rates?"
    result = run_pipeline(q)
    print(f"Route: {result['route']} | attempts: {result['attempts']} | grounded: {result['grounded']}\n")
    print(result["final_answer"])
