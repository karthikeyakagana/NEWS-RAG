"""Scripted stand-ins for the real agents, used to test control flow with no API calls."""

from collections import Counter


def make_stub_agents(route: str, verdicts: list[bool]) -> tuple[dict, Counter]:
    """Return (agents, call_counter). `verdicts` are returned by the validator in order;
    once exhausted, the last verdict repeats."""
    calls = Counter()
    verdict_iter = iter(verdicts)
    last = {"v": verdicts[-1]}

    def stub_route(question):
        calls["route"] += 1
        return route

    def stub_live_search(query):
        calls["live_search"] += 1
        return [{"title": f"Result for {query}", "content": "...", "url": "https://example.com", "published_date": "today"}]

    def stub_format_search(results):
        return "\n".join(r["title"] for r in results)

    def stub_retrieve(query):
        calls["retrieve"] += 1
        return [{"content": "background", "source": "glossary.txt"}]

    def stub_format_background(results):
        return "background"

    def stub_synthesize(question, search_context, background_context, feedback=None):
        calls["synthesize"] += 1
        return f"draft {calls['synthesize']}"

    def stub_validate(question, answer, search_context, background_context):
        calls["validate"] += 1
        try:
            last["v"] = next(verdict_iter)
        except StopIteration:
            pass
        return {"grounded": last["v"], "issues": [] if last["v"] else ["unsupported claim"]}

    def stub_rewrite(question, previous_query, issues):
        calls["rewrite"] += 1
        return f"{question} (rewrite {calls['rewrite']})"

    agents = {
        "route": stub_route,
        "live_search": stub_live_search,
        "format_search": stub_format_search,
        "retrieve": stub_retrieve,
        "format_background": stub_format_background,
        "synthesize": stub_synthesize,
        "validate": stub_validate,
        "rewrite": stub_rewrite,
    }
    return agents, calls
