"""Simple retrieval evaluation script for DocuMind sample corpus."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingestion import chunk_text
from app.retriever import HybridRetriever

EVAL_CASES = [
    ("How does DocuMind score chunks during retrieval?", "rag_architecture.md"),
    ("How can I keep Flutter ListView scrolling smooth?", "flutter_performance.md"),
    ("What file replaces setup.py in modern Python projects?", "python_packaging.md"),
]


def main() -> None:
    retriever = HybridRetriever()
    for path in sorted((ROOT / "sample_docs").glob("*.md")):
        retriever.add_chunks(chunk_text(path.read_text(encoding="utf-8"), path.name, 140, 30))

    hits_at_1 = 0
    for question, expected_source in EVAL_CASES:
        top = retriever.search(question, top_k=1)
        matched = bool(top and top[0].chunk.source == expected_source)
        hits_at_1 += int(matched)
        status = "PASS" if matched else "FAIL"
        print(f"[{status}] {question} -> {top[0].chunk.source if top else 'none'}")

    accuracy = hits_at_1 / len(EVAL_CASES)
    print(f"\nRecall@1: {hits_at_1}/{len(EVAL_CASES)} ({accuracy:.0%})")
    if hits_at_1 < len(EVAL_CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
