# DocuMind RAG Assistant (AI / NLP + FastAPI)

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)](#testing)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An **offline-first Retrieval-Augmented Generation (RAG)** service built with **FastAPI**. It ingests Markdown, TXT, and PDF documents, splits them into overlapping chunks, retrieves context with a hybrid **BM25 + TF-IDF cosine** ranker, and generates grounded answers with source citations and confidence scores — zero paid API keys required.

## Architecture

```mermaid
flowchart LR
    Docs["MD / TXT / PDF Docs"] --> Chunker["Overlapping Word Chunker"]
    Chunker --> Index["HybridRetriever (BM25 + TF-IDF Cosine)"]
    User["Query (Web UI / REST)"] --> Index
    Index --> Synth["AnswerGenerator Interface"]
    Synth --> Local["LocalExtractiveGenerator (default)"]
    Synth -.-> Ext["OpenAI / Gemini / Ollama Hook"]
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web UI or `http://127.0.0.1:8000/docs` for interactive Swagger docs.

## Evaluation & Testing

```bash
pytest
python scripts/eval_retrieval.py
```

## License

MIT © 2026 Rahul Kumar
