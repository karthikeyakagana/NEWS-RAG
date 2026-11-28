r"""The full self-correcting pipeline as a LangGraph StateGraph.

    START -> router --LIVE--> live_search -> retriever -> synthesizer -> validator
                   \--STATIC-------------->/                                |
    validator --pass / out of attempts--> finalize -> END
    validator --fail, LIVE--> rewriter -> live_search -> ... (new search query)
    validator --fail, STATIC--> synthesizer (retry with the validator's feedback)
"""

from typing import Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from src import config
from src.agents import failure_message, get_default_agents

RECURSION_LIMIT = 50


class PipelineState(TypedDict, total=False):
    question: str
    route: str
    search_query: str
    search_context: str
    background_context: str
    sources: list[dict]
    answer: str
    grounded: bool
    issues: list[str]
    attempts: int
    history: list[dict]
    final_answer: str


def build_graph(agents: dict | None = None, max_retries: int = config.MAX_RETRIES):
    a = agents or get_default_agents()
    max_attempts = max_retries + 1

    def router_node(state: PipelineState) -> dict:
        return {
            "route": a["route"](state["question"]),
            "search_query": state["question"],
            "search_context": "",
            "sources": [],
            "issues": [],
            "attempts": 0,
            "history": [],
        }

    def live_search_node(state: PipelineState) -> dict:
        results = a["live_search"](state["search_query"])
        return {
            "search_context": a["format_search"](results),
            "sources": [
                {"title": r.get("title"), "url": r.get("url"), "published_date": r.get("published_date")}
                for r in results
            ],
        }

    def retriever_node(state: PipelineState) -> dict:
        if state.get("background_context"):
            return {}  # background depends only on the question; reuse it on retries
        return {"background_context": a["format_background"](a["retrieve"](state["question"]))}

    def synthesizer_node(state: PipelineState) -> dict:
        attempts = state.get("attempts", 0)
        answer = a["synthesize"](
            state["question"],
            state.get("search_context", ""),
            state.get("background_context", ""),
            state.get("issues") if attempts > 0 else None,
        )
        return {"answer": answer, "attempts": attempts + 1}

    def validator_node(state: PipelineState) -> dict:
        verdict = a["validate"](
            state["question"],
            state["answer"],
            state.get("search_context", ""),
            state.get("background_context", ""),
        )
        entry = {
            "attempt": state["attempts"],
            "search_query": state["search_query"] if state["route"] == "LIVE" else None,
            "answer": state["answer"],
            "grounded": verdict["grounded"],
            "issues": verdict["issues"],
        }
        return {
            "grounded": verdict["grounded"],
            "issues": verdict["issues"],
            "history": state.get("history", []) + [entry],
        }

    def rewriter_node(state: PipelineState) -> dict:
        return {
            "search_query": a["rewrite"](state["question"], state["search_query"], state.get("issues", []))
        }

    def finalize_node(state: PipelineState) -> dict:
        if state.get("grounded"):
            return {"final_answer": state["answer"]}
        return {"final_answer": failure_message(state.get("issues", []))}

    def after_router(state: PipelineState) -> str:
        return "live_search" if state["route"] == "LIVE" else "retriever"

    def after_validator(state: PipelineState) -> str:
        if state["grounded"] or state["attempts"] >= max_attempts:
            return "finalize"
        return "rewriter" if state["route"] == "LIVE" else "synthesizer"

    graph = StateGraph(PipelineState)
    graph.add_node("router", router_node)
    graph.add_node("live_search", live_search_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("validator", validator_node)
    graph.add_node("rewriter", rewriter_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", after_router, {"live_search": "live_search", "retriever": "retriever"})
    graph.add_edge("live_search", "retriever")
    graph.add_edge("retriever", "synthesizer")
    graph.add_edge("synthesizer", "validator")
    graph.add_conditional_edges(
        "validator",
        after_validator,
        {"finalize": "finalize", "rewriter": "rewriter", "synthesizer": "synthesizer"},
    )
    graph.add_edge("rewriter", "live_search")
    graph.add_edge("finalize", END)
    return graph.compile()


def run_query(question: str, graph=None) -> dict:
    graph = graph or build_graph()
    return graph.invoke({"question": question}, {"recursion_limit": RECURSION_LIMIT})


def stream_query(question: str, graph=None) -> Iterator[tuple[str, dict, dict]]:
    """Yield (node_name, node_update, accumulated_state) after every step.

    Uses stream_mode="updates" so a UI can show each step as it happens.
    The final accumulated_state equals what graph.invoke() would return.
    """
    graph = graph or build_graph()
    state: dict = {"question": question}
    for update in graph.stream(
        {"question": question}, {"recursion_limit": RECURSION_LIMIT}, stream_mode="updates"
    ):
        for node, delta in update.items():
            state.update(delta or {})
            yield node, (delta or {}), dict(state)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the latest news about interest rates?"
    for node, _, s in stream_query(q):
        print(f"[{node}] attempts={s.get('attempts', 0)}")
    print(f"\nRoute: {s['route']} | attempts: {s['attempts']} | grounded: {s['grounded']}\n")
    print(s["final_answer"])
