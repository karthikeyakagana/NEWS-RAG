"""Build the Chroma background knowledge base and compare chunking strategies.

Usage:  python -m scripts.build_kb
"""

from src import knowledge_base


def main() -> None:
    docs = knowledge_base.load_documents()
    print(f"{'Source file':<28}{'naive':>8}{'paragraph':>12}")
    for name, text in docs.items():
        naive = len(knowledge_base.naive_chunk_text(text))
        para = len(knowledge_base.chunk_text(text))
        print(f"{name:<28}{naive:>8}{para:>12}")

    print("\nBuilding Chroma index (first run downloads the embedding model)...")
    counts = knowledge_base.build_index()
    print(f"Indexed {sum(counts.values())} chunks: {counts}")

    print("\nSanity check: 'What is a ceasefire?'")
    top = knowledge_base.search("What is a ceasefire?", k=1)[0]
    print(f"  top hit ({top['source']}): {top['content'][:120]}...")


if __name__ == "__main__":
    main()
