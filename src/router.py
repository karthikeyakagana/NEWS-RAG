"""Router agent: decides whether a query needs live news (LIVE) or only background
knowledge (STATIC). Defaults to LIVE when unsure, since over-searching is safer
than silently answering from stale knowledge.
"""

from src.llm import chat

ROUTER_SYSTEM_PROMPT = """You are a query router for a news research assistant.

Classify the user's question into exactly one category:
- LIVE: needs current or recent information (today's news, latest developments,
  recent prices, ongoing events, anything time-sensitive).
- STATIC: answerable from general background knowledge (definitions, how
  something works, historical context, what an organization does).

Respond with exactly one word: LIVE or STATIC."""


def parse_route(text: str) -> str:
    """Fail-safe parsing: anything other than an unambiguous STATIC becomes LIVE."""
    upper = (text or "").strip().upper()
    if "STATIC" in upper and "LIVE" not in upper:
        return "STATIC"
    return "LIVE"


def route_query(question: str) -> str:
    raw = chat(ROUTER_SYSTEM_PROMPT, question, temperature=0.0, max_tokens=512)
    return parse_route(raw)
