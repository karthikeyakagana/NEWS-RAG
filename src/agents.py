"""Default agent functions, collected in one dict.

Both pipelines accept an `agents` dict so tests can swap in stubs and verify
control flow without making any API calls.
"""


def get_default_agents() -> dict:
    from src import live_search, retriever, rewriter, router, synthesizer, validator

    return {
        "route": router.route_query,
        "live_search": live_search.live_search,
        "format_search": live_search.format_search_results,
        "retrieve": retriever.retrieve_background,
        "format_background": retriever.format_background_results,
        "synthesize": synthesizer.synthesize,
        "validate": validator.validate,
        "rewrite": rewriter.rewrite_query,
    }


def failure_message(issues: list[str]) -> str:
    details = "\n".join(f"- {i}" for i in issues) if issues else "- (no details)"
    return (
        "I could not produce an answer that passed fact-checking after the maximum "
        "number of attempts, so I'm not going to present an unverified answer.\n\n"
        f"Remaining issues:\n{details}"
    )
