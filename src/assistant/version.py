# Locked per ADR-030. Bumping any value here invalidates the semantic cache (a new
# hash is computed) — required whenever the model, embeddings, prompt, or corpus change.
ASSISTANT_VERSION = {
    "model": "stub-extractive-v1",  # swap once Vertex AI (Gemini) generation is wired in
    "embedding_model": "stub-hash-v1",  # swap once Vertex AI embeddings are wired in
    "prompt_version": "v1.0",
    "corpus_version": "2026-07-12",  # date of the last successful ingestion run
    "chunk_strategy": "paragraph-350-overlap-50",
}
