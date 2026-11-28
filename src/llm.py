"""Thin wrapper around the Groq chat API used by every LLM-backed agent."""

from functools import lru_cache

from src import config


@lru_cache(maxsize=1)
def get_client():
    if not config.GROQ_API_KEY or config.GROQ_API_KEY.startswith("your_"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    from groq import Groq

    return Groq(api_key=config.GROQ_API_KEY)


def chat(
    system: str,
    user: str,
    *,
    temperature: float | None = None,
    json_mode: bool = False,
    max_tokens: int = 2048,
) -> str:
    """Single-turn chat completion. Returns the assistant's text, stripped."""
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = get_client().chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=config.LLM_TEMPERATURE if temperature is None else temperature,
        max_completion_tokens=max_tokens,
        **kwargs,
    )
    return (response.choices[0].message.content or "").strip()
