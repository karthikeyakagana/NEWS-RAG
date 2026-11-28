"""Check that both API keys load and work.

Usage:  python -m scripts.test_connection
"""

from src import config


def main() -> None:
    print(f"GROQ_API_KEY:   {'set' if config.GROQ_API_KEY and not config.GROQ_API_KEY.startswith('your_') else 'MISSING'}")
    print(f"TAVILY_API_KEY: {'set' if config.TAVILY_API_KEY and not config.TAVILY_API_KEY.startswith('your_') else 'MISSING'}")
    if not config.has_api_keys():
        raise SystemExit("Keys missing: make sure they're in .env (not .env.example).")

    from src.llm import chat
    print(f"Groq ({config.LLM_MODEL}):", chat("Reply with one word.", "Say OK.", max_tokens=256))

    from src.live_search import live_search
    results = live_search("latest news", max_results=1)
    print("Tavily:", results[0]["title"] if results else "no results")


if __name__ == "__main__":
    main()
