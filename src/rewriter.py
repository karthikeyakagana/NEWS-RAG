"""Query rewriter: turns the validator's issues into a better-targeted search query.

Guards against a bug found in testing: the rewriter once produced
'... latest news June 2024 rate around 3.6% source verification"}' - a stray
JSON artifact plus an invented date. The prompt now forbids new facts, and the
output is cleaned, falling back to the original query if it looks suspicious.
"""

import re

from src.llm import chat

REWRITER_SYSTEM_PROMPT = """You rewrite web search queries for a news research assistant.

A previous answer failed fact-checking. Given the original question, the
previous search query, and the fact-checker's issues, write ONE improved search
query that is more likely to find relevant, current, verifiable sources.

Rules:
- Do NOT introduce new dates, numbers, names, or facts that are not in the
  original question or the listed issues. You do not know the current date,
  and guessing one is worse than leaving it out.
- Words like "latest" or "today" are fine.
- Output only the query text: no quotes, no JSON, no explanation."""

MAX_QUERY_CHARS = 300


def clean_rewritten_query(text: str, fallback: str) -> str:
    """Strip quote/brace/JSON artifacts; return fallback if the result looks wrong."""
    if not text:
        return fallback
    query = text.strip().splitlines()[0].strip()
    if query.startswith(("{", "[")) or re.search(r'"\s*:', query):
        return fallback  # model returned JSON instead of a plain query
    query = re.sub(r"^(rewritten\s+)?(search\s+)?query\s*:\s*", "", query, flags=re.I)
    query = query.strip().strip("`'\"{}[] ")
    query = re.sub(r"[\"'}\]]+$", "", query).strip()
    query = re.sub(r"\s{2,}", " ", query)

    suspicious = (
        not query
        or len(query) > MAX_QUERY_CHARS
        or any(ch in query for ch in "{}[]")
        or query.lower().startswith(("sorry", "i cannot", "i can't"))
    )
    return fallback if suspicious else query


def rewrite_query(original_question: str, previous_query: str, issues: list[str]) -> str:
    issue_text = "\n".join(f"- {i}" for i in issues) or "- (no specific issues given)"
    user = (
        f"Original question: {original_question}\n"
        f"Previous search query: {previous_query}\n"
        f"Fact-checker issues:\n{issue_text}"
    )
    raw = chat(REWRITER_SYSTEM_PROMPT, user, temperature=0.3, max_tokens=512)
    return clean_rewritten_query(raw, fallback=original_question)
