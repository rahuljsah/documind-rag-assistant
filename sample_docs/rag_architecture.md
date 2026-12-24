# DocuMind Architecture Notes

DocuMind implements a lightweight Retrieval-Augmented Generation (RAG) pipeline designed to run reliably without external API keys. Documents are normalized, tokenized with stopword filtering, and split into overlapping word windows so facts near chunk boundaries are preserved.

During retrieval, DocuMind computes both BM25 lexical scores and TF-IDF cosine similarity for every indexed chunk. It normalizes both signals and ranks hits using a weighted hybrid score (55% BM25, 45% cosine). Finally, an extractive synthesizer selects the highest-overlap sentences to produce a grounded answer alongside source citations and confidence scores.
