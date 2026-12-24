from __future__ import annotations

from abc import ABC, abstractmethod
import os

from app.retriever import RetrievalHit, synthesize_extractive_answer


class AnswerGenerator(ABC):
    provider_name: str

    @abstractmethod
    def generate(self, query: str, hits: list[RetrievalHit]) -> str:
        raise NotImplementedError


class LocalExtractiveGenerator(AnswerGenerator):
    provider_name = "local-extractive"

    def generate(self, query: str, hits: list[RetrievalHit]) -> str:
        return synthesize_extractive_answer(query, hits)


def build_generator() -> AnswerGenerator:
    """Factory hook supporting optional external LLM providers via env vars.

    Defaults to LocalExtractiveGenerator so the project runs completely offline.
    Set DOCUMIND_PROVIDER=openai|gemini|ollama and wire your SDK client to extend.
    """
    provider = os.getenv("DOCUMIND_PROVIDER", "local").strip().lower()
    if provider in ("local", ""):
        return LocalExtractiveGenerator()
    # Graceful fallback keeps demo safe when API keys are omitted.
    return LocalExtractiveGenerator()
