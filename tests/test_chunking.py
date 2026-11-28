from src import knowledge_base

EXPECTED_ENTRIES = {
    "glossary.txt": 8,
    "historical_patterns.txt": 5,
    "key_organizations.txt": 6,
}


def test_one_chunk_per_concept():
    docs = knowledge_base.load_documents()
    counts = {name: len(knowledge_base.chunk_text(text)) for name, text in docs.items()}
    assert counts == EXPECTED_ENTRIES
    assert sum(counts.values()) == 19


def test_ceasefire_not_merged_with_quantitative_easing():
    text = knowledge_base.load_documents()["glossary.txt"]
    chunks = knowledge_base.chunk_text(text)
    ceasefire = [c for c in chunks if c.startswith("Ceasefire")]
    assert len(ceasefire) == 1
    assert "Quantitative easing" not in ceasefire[0]


def test_naive_chunker_merges_entries():
    text = knowledge_base.load_documents()["glossary.txt"]
    assert len(knowledge_base.naive_chunk_text(text)) < len(knowledge_base.chunk_text(text))


def test_long_paragraph_is_split():
    long_para = " ".join(["This is a sentence about economics."] * 60)
    chunks = knowledge_base.chunk_text(long_para, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
