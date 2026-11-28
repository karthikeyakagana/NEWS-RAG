"""Live news search agent backed by the Tavily API."""

from src import config


def _client():
    if not config.TAVILY_API_KEY or config.TAVILY_API_KEY.startswith("your_"):
        raise RuntimeError(
            "TAVILY_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    from tavily import TavilyClient

    return TavilyClient(api_key=config.TAVILY_API_KEY)


def live_search(query: str, max_results: int = config.MAX_SEARCH_RESULTS) -> list[dict]:
    """Return clean, LLM-ready results: title, content snippet, URL, publish date."""
    response = _client().search(
        query=query,
        topic="news",
        max_results=max_results,
        search_depth="basic",
    )
    return [
        {
            "title": r.get("title", ""),
            "content": r.get("content", ""),
            "url": r.get("url", ""),
            "published_date": r.get("published_date") or "unknown",
        }
        for r in response.get("results", [])
    ]


def format_search_results(results: list[dict]) -> str:
    if not results:
        return "No live search results found."
    blocks = []
    for i, r in enumerate(results, 1):
        blocks.append(
            f"[Source {i}] {r['title']}\n"
            f"Published: {r['published_date']}\n"
            f"URL: {r['url']}\n"
            f"{r['content']}"
        )
    return "\n\n".join(blocks)
