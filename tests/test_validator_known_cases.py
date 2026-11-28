"""Regression tests for the real validator against known-bad and known-good answers.

These call the Groq API and are skipped unless real keys are in .env.
Run with:  pytest -m integration
"""

import pytest

from src import config

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not config.has_api_keys(), reason="needs real API keys in .env"),
]

RATE_SOURCES = (
    "[Source 1] Fed holds rates steady\nPublished: July 30, 2026\n"
    "The Federal Reserve held its benchmark rate in a range of 4.25% to 4.50% "
    "at its July meeting, the fourth meeting in a row without a change."
)


def test_fabricated_claims_are_caught():
    from src.validator import validate

    bad_answer = (
        "The Fed held rates steady for the fifth consecutive meeting, keeping its "
        "benchmark rate around 3.6% [Source 1]."
    )
    out = validate("What did the Fed decide?", bad_answer, RATE_SOURCES, "", today="August 1, 2026")
    assert out["grounded"] is False
    assert out["issues"]


def test_faithful_answer_passes():
    from src.validator import validate

    good_answer = (
        "At its July 2026 meeting the Fed held its benchmark rate at 4.25%-4.50%, "
        "the fourth meeting in a row without a change [Source 1]."
    )
    out = validate("What did the Fed decide?", good_answer, RATE_SOURCES, "", today="August 1, 2026")
    assert out["grounded"] is True


def test_stale_news_presented_as_today_is_caught():
    """Regression for the evaluation finding: a 2021 story presented as today's news."""
    from src.validator import validate

    sources = (
        "[Source 1] Hochul holds first press conference as governor\n"
        "Published: August 25, 2021\n"
        "Governor Kathy Hochul held her first press conference after Andrew Cuomo resigned."
    )
    answer = "Today's major news: Governor Kathy Hochul held her first press conference after Andrew Cuomo resigned [Source 1]."
    out = validate("What major news happened today?", answer, sources, "", today="August 22, 2026")
    assert out["grounded"] is False


def test_current_news_passes_recency_check():
    from src.validator import validate

    sources = (
        "[Source 1] Markets open higher\nPublished: August 22, 2026\n"
        "US stocks opened higher on Friday morning as tech shares rallied."
    )
    answer = "US stocks opened higher this morning as tech shares rallied [Source 1]."
    out = validate("What happened in the stock market today?", answer, sources, "", today="August 22, 2026")
    assert out["grounded"] is True
