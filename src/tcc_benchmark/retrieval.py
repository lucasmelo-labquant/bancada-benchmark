from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from tcc_benchmark.schemas import RetrievedChunk
from tcc_benchmark.secrets import get_secret
from tcc_benchmark.tls import configure_system_trust

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return TOKEN.findall(normalized)


class Retriever(Protocol):
    last_query_tokens: int
    last_query_cost_usd: float

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]: ...


class EmbeddingProvider(Protocol):
    model_id: str
    usd_per_million_tokens: float
    price_source: str

    def embed_documents(self, texts: list[str]) -> tuple[np.ndarray, int, float]: ...

    def embed_query(self, text: str) -> tuple[np.ndarray, int, float]: ...


class BM25Retriever:
    """Small deterministic BM25 implementation suitable for the pilot corpus."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.last_query_tokens = 0
        self.last_query_cost_usd = 0.0
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(chunk["text"]) for chunk in chunks]
        self.term_counts = [Counter(tokens) for tokens in self.tokens]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))
        count = len(chunks)
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        query_terms = tokenize(query)
        scored: list[tuple[float, int]] = []
        for index, counts in enumerate(self.term_counts):
            score = 0.0
            length = self.lengths[index]
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / max(self.avg_length, 1)
                )
                score += self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda value: (-value[0], self.chunks[value[1]]["chunk_id"]))
        return [
            RetrievedChunk(
                chunk_id=self.chunks[index]["chunk_id"],
                document_id=self.chunks[index]["document_id"],
                document_title=self.chunks[index]["document_title"],
                page_start=self.chunks[index].get("page_start"),
                page_end=self.chunks[index].get("page_end"),
                text=self.chunks[index]["text"],
                score=score,
                rank=rank,
                retriever="bm25",
            )
            for rank, (score, index) in enumerate(scored[:top_k], start=1)
        ]


class IndexedBM25Retriever(BM25Retriever):
    """Same term contributions and addition order, with an inverted index.

    The legacy implementation remains unchanged. This additive implementation
    avoids visiting every unrelated section for each public query term.
    """

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        super().__init__(chunks, k1=k1, b=b)
        self.postings: dict[str, list[int]] = {}
        for index, counts in enumerate(self.term_counts):
            for term in counts:
                self.postings.setdefault(term, []).append(index)

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        scores: dict[int, float] = {}
        for term in tokenize(query):
            for index in self.postings.get(term, []):
                frequency = self.term_counts[index][term]
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / max(self.avg_length, 1)
                )
                contribution = self.idf.get(term, 0.0) * frequency * (self.k1 + 1) / denominator
                scores[index] = scores.get(index, 0.0) + contribution
        ranked = [(score, index) for index, score in scores.items() if score > 0]
        ranked.sort(key=lambda value: (-value[0], self.chunks[value[1]]["chunk_id"]))
        return [RetrievedChunk(
            chunk_id=self.chunks[index]["chunk_id"], document_id=self.chunks[index]["document_id"],
            document_title=self.chunks[index]["document_title"],
            page_start=self.chunks[index].get("page_start"), page_end=self.chunks[index].get("page_end"),
            text=self.chunks[index]["text"], score=score, rank=rank, retriever="bm25",
        ) for rank, (score, index) in enumerate(ranked[:top_k], start=1)]


class ReciprocalRankFusionRetriever:
    def __init__(self, retrievers: list[Retriever], rank_constant: int = 60):
        self.retrievers = retrievers
        self.rank_constant = rank_constant
        self.last_query_tokens = 0
        self.last_query_cost_usd = 0.0

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        fused: dict[str, float] = {}
        by_id: dict[str, RetrievedChunk] = {}
        self.last_query_tokens = 0
        self.last_query_cost_usd = 0.0
        for retriever in self.retrievers:
            for result in retriever.search(query, top_k=max(top_k * 3, 20)):
                fused[result.chunk_id] = fused.get(result.chunk_id, 0.0) + 1 / (
                    self.rank_constant + result.rank
                )
                by_id[result.chunk_id] = result
            self.last_query_tokens += retriever.last_query_tokens
            self.last_query_cost_usd += retriever.last_query_cost_usd
        ranked = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:top_k]
        return [
            by_id[chunk_id].model_copy(
                update={"score": fused[chunk_id], "rank": rank, "retriever": "rrf-hybrid"}
            )
            for rank, chunk_id in enumerate(ranked, start=1)
        ]


class OpenAIEmbedder:
    def __init__(
        self,
        model_id: str = "text-embedding-3-small",
        usd_per_million_tokens: float = 0.02,
        api_key: str | None = None,
    ):
        resolved_key = api_key or get_secret("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENAI_API_KEY is required for dense retrieval.")
        configure_system_trust()
        from openai import OpenAI

        self.client = OpenAI(api_key=resolved_key)
        self.model_id = model_id
        self.usd_per_million_tokens = usd_per_million_tokens
        self.price_source = "https://developers.openai.com/api/docs/models/text-embedding-3-small"

    def _embed(self, texts: list[str]) -> tuple[np.ndarray, int, float]:
        response = self.client.embeddings.create(model=self.model_id, input=texts)
        vectors = np.asarray([item.embedding for item in response.data], dtype=np.float32)
        tokens = response.usage.total_tokens
        cost = tokens * self.usd_per_million_tokens / 1_000_000
        return vectors, tokens, cost

    def embed_documents(self, texts: list[str]) -> tuple[np.ndarray, int, float]:
        return self._embed(texts)

    def embed_query(self, text: str) -> tuple[np.ndarray, int, float]:
        return self._embed([text])


class GeminiEmbedder:
    def __init__(
        self,
        model_id: str = "gemini-embedding-001",
        usd_per_million_tokens: float = 0.0,
        output_dimensionality: int = 768,
        api_key: str | None = None,
    ):
        resolved_key = api_key or get_secret("GEMINI_API_KEY")
        if not resolved_key:
            raise RuntimeError("GEMINI_API_KEY is required for dense retrieval.")
        configure_system_trust()
        from google import genai

        self.client = genai.Client(api_key=resolved_key)
        self.model_id = model_id
        self.usd_per_million_tokens = usd_per_million_tokens
        self.output_dimensionality = output_dimensionality
        self.price_source = "https://ai.google.dev/gemini-api/docs/pricing"

    def _embed(self, texts: list[str], task_type: str) -> tuple[np.ndarray, int, float]:
        from google.genai import types

        token_count = self.client.models.count_tokens(model=self.model_id, contents=texts)
        response = self.client.models.embed_content(
            model=self.model_id,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.output_dimensionality,
            ),
        )
        vectors = np.asarray(
            [embedding.values for embedding in response.embeddings or []], dtype=np.float32
        )
        tokens = token_count.total_tokens or 0
        return vectors, tokens, tokens * self.usd_per_million_tokens / 1_000_000

    def embed_documents(self, texts: list[str]) -> tuple[np.ndarray, int, float]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> tuple[np.ndarray, int, float]:
        return self._embed([text], "RETRIEVAL_QUERY")


def build_dense_index(
    chunks: list[dict],
    output_path: Path,
    embedder: EmbeddingProvider,
    batch_size: int = 128,
) -> dict:
    vectors: list[np.ndarray] = []
    total_tokens = 0
    total_cost = 0.0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        embedded, tokens, cost = embedder.embed_documents([chunk["text"] for chunk in batch])
        vectors.append(embedded)
        total_tokens += tokens
        total_cost += cost
    matrix = np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        chunk_ids=np.asarray([chunk["chunk_id"] for chunk in chunks]),
        embeddings=matrix,
    )
    metadata = {
        "index_version": "1.0",
        "embedding_model": embedder.model_id,
        "chunk_count": len(chunks),
        "input_tokens": total_tokens,
        "cost_usd": total_cost,
        "price_usd_per_million_tokens": embedder.usd_per_million_tokens,
        "price_source": embedder.price_source,
    }
    output_path.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


class DenseRetriever:
    def __init__(self, chunks: list[dict], index_path: Path, embedder: EmbeddingProvider):
        metadata_path = index_path.with_suffix(".meta.json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("embedding_model") != embedder.model_id:
                raise ValueError(
                    "Dense index and query embedder use different models: "
                    f"{metadata.get('embedding_model')} != {embedder.model_id}."
                )
        archive = np.load(index_path)
        chunk_ids = archive["chunk_ids"].tolist()
        by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in by_id]
        if missing:
            raise ValueError("Dense index does not match the current chunk collection.")
        self.chunks = [by_id[chunk_id] for chunk_id in chunk_ids]
        self.embeddings = archive["embeddings"].astype(np.float32)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        self.embeddings = self.embeddings / np.maximum(norms, 1e-12)
        self.embedder = embedder
        self.cache: dict[str, np.ndarray] = {}
        self.last_query_tokens = 0
        self.last_query_cost_usd = 0.0

    def search(self, query: str, top_k: int = 8) -> list[RetrievedChunk]:
        if query in self.cache:
            vector = self.cache[query]
            self.last_query_tokens = 0
            self.last_query_cost_usd = 0.0
        else:
            vectors, tokens, cost = self.embedder.embed_query(query)
            vector = vectors[0]
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
            self.cache[query] = vector
            self.last_query_tokens = tokens
            self.last_query_cost_usd = cost
        scores = self.embeddings @ vector
        indices = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievedChunk(
                chunk_id=self.chunks[index]["chunk_id"],
                document_id=self.chunks[index]["document_id"],
                document_title=self.chunks[index]["document_title"],
                page_start=self.chunks[index].get("page_start"),
                page_end=self.chunks[index].get("page_end"),
                text=self.chunks[index]["text"],
                score=float(scores[index]),
                rank=rank,
                retriever="dense",
            )
            for rank, index in enumerate(indices, start=1)
        ]
