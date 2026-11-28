"""Output-parsing safeguards for the router, validator, and rewriter (no API calls)."""

from src.rewriter import clean_rewritten_query
from src.router import parse_route
from src.validator import parse_validation


# --- Router fail-safe -------------------------------------------------------
def test_router_parses_static():
    assert parse_route("STATIC") == "STATIC"
    assert parse_route(" static\n") == "STATIC"


def test_router_defaults_to_live_when_ambiguous():
    assert parse_route("LIVE") == "LIVE"
    assert parse_route("") == "LIVE"
    assert parse_route("Could be LIVE or STATIC") == "LIVE"
    assert parse_route("I'm not sure") == "LIVE"


# --- Validator JSON parsing -------------------------------------------------
def test_validator_parses_json():
    out = parse_validation('{"grounded": false, "issues": ["fifth consecutive meeting is unsupported"]}')
    assert out == {"grounded": False, "issues": ["fifth consecutive meeting is unsupported"]}


def test_validator_parses_json_wrapped_in_text():
    out = parse_validation('Here you go:\n```json\n{"grounded": true, "issues": []}\n```')
    assert out == {"grounded": True, "issues": []}


def test_validator_unparseable_counts_as_not_grounded():
    out = parse_validation("looks fine to me")
    assert out["grounded"] is False


# --- Rewriter cleanup (regression for the fabricated-date / JSON-artifact bug) ----
def test_rewriter_strips_json_artifacts():
    raw = 'Federal Reserve interest rate decision latest news source verification"}'
    assert clean_rewritten_query(raw, "fallback") == "Federal Reserve interest rate decision latest news source verification"


def test_rewriter_strips_prefix_and_quotes():
    assert clean_rewritten_query('Query: "Tesla latest news"', "fallback") == "Tesla latest news"


def test_rewriter_falls_back_on_suspicious_output():
    assert clean_rewritten_query('{"query": "x"}', "original question") == "original question"
    assert clean_rewritten_query("", "original question") == "original question"
    assert clean_rewritten_query("x" * 400, "original question") == "original question"
