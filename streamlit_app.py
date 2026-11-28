"""Streamlit UI for the self-correcting news research agent.

Run with:  streamlit run streamlit_app.py

Uses LangGraph's .stream(stream_mode="updates") so each pipeline step shows up
live instead of behind a blank loading screen.
"""

import streamlit as st

from src import config
from src.langgraph_pipeline import build_graph, stream_query

st.set_page_config(page_title="Live News Research Agent", page_icon="📰")


@st.cache_resource
def get_graph():
    return build_graph()


def describe_step(node: str, state: dict) -> str:
    attempts = state.get("attempts", 0)
    if node == "router":
        return f"🧭 Routed as **{state['route']}**"
    if node == "live_search":
        return f"🔎 Searched live news for: _{state.get('search_query', '')}_ ({len(state.get('sources', []))} results)"
    if node == "retriever":
        return "📚 Retrieved background knowledge"
    if node == "synthesizer":
        return f"✍️ Drafted an answer (attempt {attempts})"
    if node == "validator":
        if state.get("grounded"):
            return "✅ Validator: answer is grounded"
        issues = "; ".join(state.get("issues", [])) or "unspecified"
        return f"❌ Validator rejected the draft: {issues}"
    if node == "rewriter":
        return f"🔁 Rewriting the query and retrying... new query: _{state.get('search_query', '')}_"
    if node == "finalize":
        return "🏁 Done"
    return node


st.title("📰 Self-Correcting Live News Research Agent")
st.caption(
    f"Multi-agent RAG with LangGraph · model `{config.LLM_MODEL}` · today is {config.get_today_str()}"
)

if not config.has_api_keys():
    st.warning("API keys missing. Copy `.env.example` to `.env` and add your Groq and Tavily keys.")
    st.stop()

question = st.chat_input("Ask about current events or a news concept...")

if question:
    st.chat_message("user").write(question)
    final_state: dict = {}
    with st.status("Running the pipeline...", expanded=True) as status:
        try:
            for node, _, state in stream_query(question, graph=get_graph()):
                final_state = state
                st.write(describe_step(node, state))
            status.update(label="Pipeline finished", state="complete", expanded=False)
        except Exception as exc:  # surface API errors in the UI
            status.update(label="Pipeline error", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()

    with st.chat_message("assistant"):
        st.markdown(final_state.get("final_answer", ""))
        badge = "✅ grounded" if final_state.get("grounded") else "⚠️ not verified"
        st.caption(
            f"Route: {final_state.get('route')} · attempts: {final_state.get('attempts')} · {badge}"
        )

    if final_state.get("sources"):
        with st.expander("Sources"):
            for s in final_state["sources"]:
                st.markdown(f"- [{s['title']}]({s['url']}) — published {s['published_date']}")

    with st.expander("Attempt history"):
        for h in final_state.get("history", []):
            st.markdown(f"**Attempt {h['attempt']}** · grounded: {h['grounded']}")
            if h.get("search_query"):
                st.markdown(f"Query: _{h['search_query']}_")
            if h["issues"]:
                st.markdown("Issues:\n" + "\n".join(f"- {i}" for i in h["issues"]))
