"""Retriever agent: searches the static background knowledge base.

Its interface mirrors live_search.py (retrieve_background / format_background_results
vs. live_search / format_search_results) so the synthesizer can treat both
sources identically.
"""

from src import config, knowledge_base


def retrieve_background(query: str, k: int = config.TOP_K_BACKGROUND) -> list[dict]:
    return knowledge_base.search(query, k=k)


def format_background_results(results: list[dict]) -> str:
    if not results:
        return "No background knowledge found."
    blocks = []
    for i, r in enumerate(results, 1):
        blocks.append(f"[Background {i}] (source: {r['source']})\n{r['content']}")
    return "\n\n".join(blocks)
