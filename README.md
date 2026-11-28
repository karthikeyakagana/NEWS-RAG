# Self-Correcting Live News Research Agent

A multi-agent RAG pipeline built with **LangGraph** that answers questions about current events.
It combines **live news search** (Tavily) with a **static background knowledge base** (Chroma).
A **validator** fact-checks every drafted answer, including whether the sources are actually recent.
If the check fails, the system **rewrites the query and retries** rather than return an unreliable answer, following the Corrective-RAG / Self-RAG pattern.

Runs entirely on free tiers. No GPU needed.

## Architecture

```
                         User query
                             │
                        Router agent ── LIVE ──► Live search (Tavily)
                             │                         │
                          STATIC                       ▼
                             └────────────────► Retriever (background KB, Chroma)
                                                       │
                       ┌──────────────────────► Synthesizer agent
                       │                               │
               STATIC retry                            ▼
                       │                  Validator agent (grounding + recency)
                       │                     │ pass               │ fail
                       │                     ▼                    ▼
                       └─────────────── Final answer      LIVE: Query rewriter ──► Live search
```

| Agent | File | Role |
|---|---|---|
| Router | `src/router.py` | Classifies a query as LIVE or STATIC. Ambiguous output defaults to LIVE. |
| Live search | `src/live_search.py` | Tavily news search returning title, snippet, URL and publish date. |
| Retriever | `src/retriever.py` | Searches the background KB, with the same interface as live search. |
| Synthesizer | `src/synthesizer.py` | Drafts a cited answer and is told to ignore noise and admit gaps. |
| Validator | `src/validator.py` | Strict JSON fact-check (`grounded`, `issues`), including a recency check against today's date. |
| Rewriter | `src/rewriter.py` | Turns the validator's issues into a better query and is forbidden from inventing dates or facts. |
| Graph | `src/langgraph_pipeline.py` | `StateGraph` with conditional edges for the LIVE/STATIC branch and the retry loop. |

At most `MAX_RETRIES = 3` retries, so 4 attempts in total. After that the system says it could not verify an answer instead of guessing.

## Tech stack

| Component | Service | Cost |
|---|---|---|
| LLM inference | Groq (`openai/gpt-oss-120b`) | free tier |
| Live news search | Tavily | free tier |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (local CPU) | free |
| Vector DB | Chroma (local) | free |
| Orchestration | LangGraph | open source |
| UI | Streamlit | open source |

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env              # Windows: Copy-Item .env.example .env
# then put your GROQ_API_KEY and TAVILY_API_KEY in .env (not .env.example)

python -m scripts.test_connection # checks both keys
python -m scripts.build_kb        # builds the Chroma background KB
```

## Usage

```bash
# Streaming web UI (shows each step live: routing, searching, validating, retrying)
streamlit run streamlit_app.py

# Command line
python -m src.langgraph_pipeline "What is the latest news about Tesla?"

# 20-question evaluation (10 STATIC + 10 LIVE). Logs full answers to evaluation/results/
python -m evaluation.run_evaluation --label run1
```

## Tests

```bash
pytest                 # offline: chunking, parsing safeguards, retry loop, graph structure
pytest -m integration  # live validator regression cases (needs API keys)
```

The offline tests use stubbed agents to check the control flow without any API calls:
- A LIVE query that fails twice and then passes triggers exactly 2 rewrites and 3 searches.
- A STATIC query never calls live search.
- A query that always fails stops after 4 attempts.
- `.stream()` produces the same final state as `.invoke()`.

The integration tests run the real validator on known cases: a fabricated "fifth consecutive meeting" claim and a five-year-old story presented as today's news, both of which must fail, plus good control answers that must pass.

## Design notes

- **Paragraph-based chunking.** Fixed-size chunking merged unrelated glossary entries (for example "ceasefire" with "quantitative easing"). Each paragraph is now one chunk, giving 19 chunks for 19 concepts. Run `python -m scripts.build_kb` to see the naive and paragraph-based chunk counts side by side.
- **Recency check.** The validator gets today's date and flags answers that present old sources as "latest" or "today". Without this, stale search results passed validation.
- **Rewriter safeguards.** The prompt forbids new dates or numbers, and the output is cleaned of JSON and quote artifacts. Suspicious output falls back to the original question.
- **Centralized config.** The model name and limits live in `src/config.py`, so a provider deprecating a model is a one-line change.

## Known limitations

- **Outdated facts on fresh pages.** The recency check compares publish dates. It cannot catch an outdated fact inside a freshly dated page, such as an outdated job title.
- **Missing sources.** Retrying cannot create sources that don't exist yet, such as same-day market data that hasn't been indexed.
- **Validator false negatives.** The validator's `grounded` flag can miss problems, so read the evaluation logs by hand.
- **Unverified numbers.** Numeric claims in LIVE answers are not independently re-checked.

Live-news results depend on the date you run them, so evaluation numbers will vary from run to run.
