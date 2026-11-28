"""Validator agent: strict fact-checker returning structured JSON so the pipeline
can decide programmatically whether to retry.

Includes a recency check: the validator is told today's date and must flag
answers that present old source material as "latest" / "current" news.
"""

import json
import re

from src.config import get_today_str
from src.llm import chat

VALIDATOR_SYSTEM_PROMPT = """You are a strict fact-checker.

You are given a question, a drafted answer, and the source material the answer
was supposed to be based on. Today's date is {today}.

Check the answer for:
1. Grounding: every factual claim (names, numbers, dates, events, counts such as
   "fifth consecutive") must be supported by the source material. Flag anything
   unsupported or contradicted.
2. Recency: if the answer presents information as "today", "latest", "current"
   or "recent", check the publish dates of the sources it relies on. Flag it if
   those sources are dated meaningfully earlier than today (for "today" questions,
   more than about a day old; for "latest" questions, more than a few weeks old)
   unless the answer clearly states how old the information is.
3. Internal consistency: flag claims that contradict each other.

It is acceptable for the answer to say the sources are insufficient.

Respond ONLY with JSON of the form:
{{"grounded": true or false, "issues": ["specific issue 1", "specific issue 2"]}}
Use an empty issues list when grounded is true."""


def parse_validation(text: str) -> dict:
    """Parse the validator's JSON. Unparseable output counts as not grounded."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            grounded = data.get("grounded")
            if isinstance(grounded, str):
                grounded = grounded.strip().lower() == "true"
            issues = data.get("issues") or []
            if isinstance(issues, str):
                issues = [issues]
            return {"grounded": bool(grounded), "issues": [str(i) for i in issues]}
        except (json.JSONDecodeError, AttributeError):
            pass
    return {"grounded": False, "issues": ["Validator output could not be parsed."]}


def validate(
    question: str,
    answer: str,
    search_context: str,
    background_context: str,
    today: str | None = None,
) -> dict:
    system = VALIDATOR_SYSTEM_PROMPT.format(today=today or get_today_str())
    user = (
        f"Question: {question}\n\n"
        f"=== Drafted answer ===\n{answer}\n\n"
        f"=== Live search results ===\n{search_context or 'None.'}\n\n"
        f"=== Background knowledge ===\n{background_context or 'None.'}"
    )
    raw = chat(system, user, temperature=0.0, json_mode=True, max_tokens=2048)
    return parse_validation(raw)
