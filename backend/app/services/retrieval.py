from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding

from app.core.config import settings

TOKEN_PATTERN = re.compile(r"[\w']+", re.UNICODE)
CHUNK_CHARS = 900
OVERLAP_CHARS = 140
EMBEDDING_BATCH_SIZE = 64


class EmbeddingUnavailable(RuntimeError):
    pass


def _cache_path() -> str:
    cache_dir = Path(settings.embedding_cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = Path.cwd() / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir.resolve())


@lru_cache(maxsize=1)
def _embedding_model(model_name: str) -> TextEmbedding:
    try:
        return TextEmbedding(model_name=model_name, cache_dir=_cache_path())
    except Exception as exc:
        raise EmbeddingUnavailable(
            "The local semantic embedding model is unavailable. Connect to the internet for its first free download, then retry."
        ) from exc


def embed_passages(texts: list[str], model_name: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    name = model_name or settings.embedding_model
    try:
        vectors = _embedding_model(name).embed(texts, batch_size=EMBEDDING_BATCH_SIZE)
        return [[float(value) for value in vector] for vector in vectors]
    except EmbeddingUnavailable:
        raise
    except Exception as exc:
        raise EmbeddingUnavailable("Local passage embedding failed. Retry after checking the embedding model cache.") from exc


def embed_query(question: str, model_name: str | None = None) -> list[float]:
    name = model_name or settings.embedding_model
    try:
        vector = next(iter(_embedding_model(name).query_embed([question])))
        return [float(value) for value in vector]
    except EmbeddingUnavailable:
        raise
    except Exception as exc:
        raise EmbeddingUnavailable("Local query embedding failed. Retry after checking the embedding model cache.") from exc


@dataclass
class Passage:
    document_id: int
    filename: str
    patient_id: int
    page_number: int
    extraction_method: str
    text: str
    chunk_index: int
    tokens: list[str]


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text) if len(token) > 1]


def split_passages(*, document_id: int, filename: str, patient_id: int,
                   page_number: int, extraction_method: str, text: str) -> list[Passage]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    passages = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + CHUNK_CHARS)
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + CHUNK_CHARS // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        tokens = tokenize(chunk)
        if tokens:
            passages.append(Passage(document_id, filename, patient_id, page_number,
                                    extraction_method, chunk, len(passages), tokens))
        if end >= len(normalized):
            break
        start = max(start + 1, end - OVERLAP_CHARS)
    return passages


def rank_passages(question: str, passages: list[Passage], query_embedding: list[float],
                  passage_embeddings: list[list[float]]) -> list[tuple[Passage, float]]:
    query_terms = tokenize(question)
    if not query_terms or not passages:
        return []
    document_frequency: dict[str, int] = {}
    if len(passages) != len(passage_embeddings):
        raise ValueError("Every passage must have exactly one embedding")

    for passage, passage_embedding in zip(passages, passage_embeddings):
        for term in set(passage.tokens):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    average_length = sum(len(passage.tokens) for passage in passages) / len(passages)
    if average_length == 0:
        return []

    scored: list[tuple[Passage, float, float, float]] = []
    query_dense_norm = math.sqrt(sum(value * value for value in query_embedding))
    for passage, passage_embedding in zip(passages, passage_embeddings):
        frequencies: dict[str, int] = {}
        for term in passage.tokens:
            frequencies[term] = frequencies.get(term, 0) + 1
        bm25 = 0.0
        for term in query_terms:
            tf = frequencies.get(term, 0)
            if tf == 0:
                continue
            df = document_frequency.get(term, 0)
            inverse = math.log(1 + (len(passages) - df + 0.5) / (df + 0.5))
            denominator = tf + 1.5 * (1 - 0.75 + 0.75 * len(passage.tokens) / average_length)
            bm25 += inverse * (tf * 2.5) / denominator

        # Sparse TF-IDF adds a lexical vector signal alongside BM25.
        dot = 0.0
        doc_norm = 0.0
        query_norm = 0.0
        query_tf: dict[str, int] = {}
        for term in query_terms:
            query_tf[term] = query_tf.get(term, 0) + 1
        term_weights: dict[str, float] = {}
        for term, tf in frequencies.items():
            idf = math.log((len(passages) + 1) / (document_frequency.get(term, 0) + 1)) + 1
            term_weights[term] = (1 + math.log(tf)) * idf
            doc_norm += term_weights[term] ** 2
        for term, tf in query_tf.items():
            idf = math.log((len(passages) + 1) / (document_frequency.get(term, 0) + 1)) + 1
            query_weight = (1 + math.log(tf)) * idf
            query_norm += query_weight ** 2
            dot += term_weights.get(term, 0.0) * query_weight
        cosine = dot / (math.sqrt(doc_norm) * math.sqrt(query_norm)) if doc_norm and query_norm else 0.0
        dense_dot = sum(left * right for left, right in zip(query_embedding, passage_embedding))
        passage_dense_norm = math.sqrt(sum(value * value for value in passage_embedding))
        dense_cosine = dense_dot / (query_dense_norm * passage_dense_norm) if query_dense_norm and passage_dense_norm else 0.0
        scored.append((passage, bm25, cosine, max(0.0, dense_cosine)))

    max_bm25 = max((score for _, score, _, _ in scored), default=0.0)
    ranked = [
        (passage,
         (0.45 * bm25 / max_bm25 if max_bm25 else 0.0)
         + (0.20 * cosine)
         + (0.35 * dense_cosine))
        for passage, bm25, cosine, dense_cosine in scored
    ]
    return sorted(ranked, key=lambda item: item[1], reverse=True)
