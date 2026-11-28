"""Structural tests for the LangGraph pipeline, using stubbed agents (no API calls)."""

from src.langgraph_pipeline import build_graph, run_query, stream_query
from tests.stubs import make_stub_agents


def test_live_fail_twice_then_pass():
    agents, calls = make_stub_agents("LIVE", [False, False, True])
    state = run_query("q", graph=build_graph(agents, max_retries=3))
    assert state["grounded"] is True
    assert state["attempts"] == 3
    assert calls["rewrite"] == 2
    assert calls["live_search"] == 3
    assert calls["retrieve"] == 1  # background is reused across retries
    assert state["final_answer"] == "draft 3"
    assert [h["grounded"] for h in state["history"]] == [False, False, True]


def test_static_retries_through_synthesizer_only():
    agents, calls = make_stub_agents("STATIC", [False, False, True])
    state = run_query("q", graph=build_graph(agents, max_retries=3))
    assert state["grounded"] is True
    assert calls["live_search"] == 0
    assert calls["rewrite"] == 0
    assert calls["synthesize"] == 3


def test_always_fail_gives_up():
    agents, calls = make_stub_agents("LIVE", [False])
    state = run_query("q", graph=build_graph(agents, max_retries=3))
    assert state["grounded"] is False
    assert state["attempts"] == 4
    assert calls["rewrite"] == 3
    assert "could not produce" in state["final_answer"]


def test_stream_matches_invoke():
    agents_a, _ = make_stub_agents("LIVE", [False, False, True])
    agents_b, _ = make_stub_agents("LIVE", [False, False, True])
    invoked = run_query("q", graph=build_graph(agents_a))
    steps = list(stream_query("q", graph=build_graph(agents_b)))
    streamed = steps[-1][2]
    assert streamed == invoked
    assert [s[0] for s in steps].count("rewriter") == 2
