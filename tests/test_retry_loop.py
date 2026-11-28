"""Control flow of the plain-Python self-correcting loop, using stubbed agents."""

from src.self_correcting_pipeline import run_pipeline
from tests.stubs import make_stub_agents


def test_stops_as_soon_as_grounded():
    agents, calls = make_stub_agents("LIVE", [False, True])
    result = run_pipeline("q", agents=agents, max_retries=3)
    assert result["grounded"] is True
    assert result["attempts"] == 2
    assert calls["rewrite"] == 1
    assert calls["live_search"] == 2


def test_gives_up_after_max_retries():
    agents, calls = make_stub_agents("LIVE", [False])
    result = run_pipeline("q", agents=agents, max_retries=3)
    assert result["grounded"] is False
    assert result["attempts"] == 4
    assert calls["validate"] == 4
    assert "could not produce" in result["final_answer"]


def test_static_never_searches():
    agents, calls = make_stub_agents("STATIC", [False, False, True])
    result = run_pipeline("q", agents=agents, max_retries=3)
    assert result["grounded"] is True
    assert calls["live_search"] == 0
    assert calls["rewrite"] == 0
    assert calls["synthesize"] == 3
