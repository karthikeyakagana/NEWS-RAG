"""Synthesizer agent: drafts an answer from live search results + background context."""

from src.config import get_today_str
from src.llm import chat

SYNTHESIZER_SYSTEM_PROMPT = """You are a careful news research assistant.

Answer the user's question using ONLY the provided sources.
Rules:
- Live search results are noisy. Ignore results that are irrelevant to the question.
- Use background knowledge for definitions and context, not for current facts.
- Do not invent facts, dates, numbers, or quotes that are not in the sources.
- Pay attention to publish dates. Do not present old information as "latest" or
  "current"; if the freshest sources are old, say so explicitly.
- If the sources are insufficient to answer, say so plainly instead of guessing.
- Cite sources inline as [Source N] or [Background N].
- Be concise."""


def synthesize(
    question: str,
    search_context: str,
    background_context: str,
    feedback: list[str] | None = None,
) -> str:
    parts = [
        f"Today's date: {get_today_str()}",
        f"Question: {question}",
        f"=== Live search results ===\n{search_context or 'None (not needed for this question).'}",
        f"=== Background knowledge ===\n{background_context or 'None.'}",
    ]
    if feedback:
        issues = "\n".join(f"- {issue}" for issue in feedback)
        parts.append(
            "A fact-checker rejected your previous draft for these reasons. "
            f"Fix them in the new answer:\n{issues}"
        )
    return chat(SYNTHESIZER_SYSTEM_PROMPT, "\n\n".join(parts), max_tokens=3000)
