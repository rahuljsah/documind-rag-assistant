from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from app.ingestion import Chunk, tokenize


@dataclass(frozen=True)
class RetrievalHit:
    chunk: Chunk
    score: float
    bm25_score: float
    cosine_score: float


class HybridRetriever:
    """Offline BM25 + TF-IDF cosine hybrid retriever with zero external API deps."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 0.0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        return sorted({c.source for c in self._chunks})

    def clear(self) -> None:
        self._chunks.clear()
        self._term_freqs.clear()
        self._doc_lens.clear()
        self._df.clear()
        self._avg_len = 0.0

    def remove_source(self, source: str) -> int:
        kept = [c for c in self._chunks if c.source != source]
        removed = len(self._chunks) - len(kept)
        if removed:
            self.clear()
            self.add_chunks(kept)
        return removed

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            tf = Counter(tokens)
            self._chunks.append(chunk)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                self._df[term] += 1
        total_len = sum(self._doc_lens)
        self._avg_len = total_len / len(self._chunks) if self._chunks else 0.0

    def _idf(self, term: str) -> float:
        n = len(self._chunks)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        if not self._chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        q_weights = {t: (1.0 + math.log(c)) * self._idf(t) for t, c in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        bm25_scores: list[float] = []
        cos_scores: list[float] = []

        for tf, doc_len in zip(self._term_freqs, self._doc_lens):
            # BM25 score
            bm25 = 0.0
            denom_norm = self.k1 * (1.0 - self.b + self.b * (doc_len / (self._avg_len or 1.0)))
            for t in q_tf:
                freq = tf.get(t, 0)
                if freq:
                    idf = self._idf(t)
                    bm25 += idf * ((freq * (self.k1 + 1.0)) / (freq + denom_norm))
            bm25_scores.append(bm25)

            # TF-IDF cosine similarity
            dot = 0.0
            d_sq = 0.0
            for t, freq in tf.items():
                w = (1.0 + math.log(freq)) * self._idf(t)
                d_sq += w * w
                if t in q_weights:
                    dot += w * q_weights[t]
            d_norm = math.sqrt(d_sq) or 1.0
            cos_scores.append(dot / (d_norm * q_norm))

        max_bm25 = max(bm25_scores) or 1.0
        max_cos = max(cos_scores) or 1.0

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self._chunks):
            nbm25 = bm25_scores[idx] / max_bm25
            ncos = cos_scores[idx] / max_cos
            combined = 0.55 * nbm25 + 0.45 * ncos
            if combined > 0.0:
                hits.append(
                    RetrievalHit(
                        chunk=chunk,
                        score=round(combined, 4),
                        bm25_score=round(bm25_scores[idx], 4),
                        cosine_score=round(cos_scores[idx], 4),
                    )
                )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, top_k)]


def synthesize_extractive_answer(query: str, hits: list[RetrievalHit], max_sentences: int = 3) -> str:
    """Builds a grounded answer directly from top retrieved sentences."""
    if not hits:
        return "I could not find relevant information in the indexed documents."

    q_terms = set(tokenize(query))
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()

    for hit in hits:
        sentences = re.split(r"(?<=[.!?])\s+", hit.chunk.text.strip())
        for sent in sentences:
            clean = sent.strip()
            if len(clean) < 20 or clean.lower() in seen:
                continue
            seen.add(clean.lower())
            s_terms = set(tokenize(clean))
            overlap = len(q_terms & s_terms)
            if overlap > 0:
                score = overlap + 0.6 * hit.score
                scored.append((score, clean))

    if not scored:
        return hits[0].chunk.text[:420].strip()

    scored.sort(key=lambda item: item[0], reverse=True)
    return " ".join(s for _, s in scored[:max_sentences])
