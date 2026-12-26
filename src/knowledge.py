from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from langsmith import traceable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# This local assessment app uses the repository's .env as its config source.
# Explicit path + override avoids an older shell variable silently winning in
# one process (for example Uvicorn) while ingestion reads the .env value.
load_dotenv(PROJECT_ROOT / ".env", override=True)

logger = logging.getLogger("knowledge_assistant.retrieval")
DATA_PATH = PROJECT_ROOT / "data" / "documents.json"
RRF_K = 60


def load_documents(path: Path = DATA_PATH) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        documents = json.load(file)
    if not isinstance(documents, list):
        raise ValueError("documents.json must contain a JSON list")
    return documents


def chunk_documents(documents: Iterable[dict], chunk_words: int = 90, overlap_words: int = 15) -> list[dict]:
    """Split documents into overlapping word windows and preserve source metadata."""
    if chunk_words < 1 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Require chunk_words > overlap_words >= 0")

    chunks = []
    for document in documents:
        words = document["text"].split()
        step = chunk_words - overlap_words
        for start in range(0, len(words), step):
            text = " ".join(words[start : start + chunk_words]).strip()
            if not text:
                continue
            chunks.append({
                "id": f'{document["id"]}#{start // step:04d}',
                "document_id": document["id"],
                "title": document["title"],
                "department": document["department"],
                "access_level": document["access_level"],
                "created_date": document["created_date"],
                "chunk_number": start // step,
                "text": text,
            })
            # Avoid producing an extra empty/overlap-only chunk at end.
            if start + chunk_words >= len(words):
                break
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Small in-memory Okapi BM25 index for the prototype document collection."""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(chunk["text"] + " " + chunk["title"]) for chunk in chunks]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency: Counter[str] = Counter()
        self.term_frequencies = []
        for tokens in self.tokens:
            frequencies = Counter(tokens)
            self.term_frequencies.append(frequencies)
            document_frequency.update(frequencies.keys())
        count = len(chunks)
        self.idf = {
            term: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def search(self, query: str, allowed_access: set[str], top_k: int) -> list[dict]:
        query_terms = set(tokenize(query))
        ranked = []
        for chunk, frequencies, length in zip(self.chunks, self.term_frequencies, self.lengths):
            if chunk["access_level"] not in allowed_access:
                continue
            score = 0.0
            for term in query_terms:
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                numerator = term_frequency * (self.k1 + 1)
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length / max(self.average_length, 1)
                )
                score += self.idf.get(term, 0.0) * numerator / denominator
            if score > 0:
                ranked.append((score, chunk))
        ranked.sort(key=lambda result: result[0], reverse=True)
        return [chunk for _, chunk in ranked[:top_k]]


def get_pinecone_index():
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")
    if not api_key or not index_name:
        return None
    from pinecone import Pinecone

    client = Pinecone(api_key=api_key)
    description = client.describe_index(index_name)
    return client.index(host=description.host)


def access_filter(allowed_access: set[str]) -> dict:
    return {"access_level": {"$in": sorted(allowed_access)}}


def fuse_rankings(rankings: list[list[dict]], top_k: int) -> list[dict]:
    """Combine ranked result lists with Reciprocal Rank Fusion."""
    fused: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            chunk_id = item["id"]
            if chunk_id not in fused:
                fused[chunk_id] = {**item, "fusion_score": 0.0}
            fused[chunk_id]["fusion_score"] += 1 / (RRF_K + rank)
    return sorted(fused.values(), key=lambda item: item["fusion_score"], reverse=True)[:top_k]


class HybridRetriever:
    def __init__(self, chunks: list[dict] | None = None):
        self.chunks = chunks if chunks is not None else chunk_documents(load_documents())
        self.bm25 = BM25Index(self.chunks)
        self._index = None

    @traceable(name="hybrid_document_retrieval", run_type="retriever")
    async def search(self, query: str, allowed_access: set[str], top_k: int = 4) -> tuple[list[dict], str]:
        keyword_results = self.bm25.search(query, allowed_access, top_k * 3)
        index_name = os.getenv("PINECONE_INDEX_NAME")
        pinecone_key = os.getenv("PINECONE_API_KEY")
        if not index_name or not pinecone_key:
            reason = "Pinecone credentials not configured; using local BM25"
            logger.info("dense_retrieval_skipped reason=%s", reason)
            return fuse_rankings([keyword_results], top_k), reason

        try:
            index = self._index or get_pinecone_index()
            self._index = index
            namespace = os.getenv("PINECONE_NAMESPACE", "enterprise-knowledge")
            fields = [
                "chunk_text", "title", "document_id", "department",
                "access_level", "created_date", "chunk_number",
            ]
            metadata_filter = access_filter(allowed_access)
            dense_task = asyncio.to_thread(
                index.documents.search,
                namespace=namespace,
                top_k=top_k * 3,
                score_by=[{"type": "embed", "fields": ["chunk_text"], "query": query}],
                include_fields=fields,
                filter=metadata_filter,
            )
            pinecone_bm25_task = asyncio.to_thread(
                index.documents.search,
                namespace=namespace,
                top_k=top_k * 3,
                score_by=[{"type": "text", "fields": ["chunk_text"], "query": query}],
                include_fields=fields,
                filter=metadata_filter,
            )
            dense_response, bm25_response = await asyncio.gather(dense_task, pinecone_bm25_task)

            def normalize_matches(response) -> list[dict]:
                normalized = []
                for match in response.matches:
                    access_level = match.get("access_level")
                    if access_level not in allowed_access:
                        continue
                    normalized.append({
                        "id": match.id,
                        "document_id": match.get("document_id"),
                        "title": match.get("title"),
                        "department": match.get("department"),
                        "access_level": access_level,
                        "created_date": match.get("created_date"),
                        "chunk_number": match.get("chunk_number"),
                        "text": match.get("chunk_text", ""),
                    })
                return normalized

            dense_results = normalize_matches(dense_response)
            pinecone_bm25_results = normalize_matches(bm25_response)
            combined = fuse_rankings([pinecone_bm25_results, dense_results], top_k)
            return combined, "hybrid retrieval: Pinecone BM25 + integrated dense embedding (RRF fusion)"
        except Exception as exc:
            logger.exception("dense_retrieval_failed; falling back to BM25")
            return fuse_rankings([keyword_results], top_k), f"Pinecone search unavailable ({type(exc).__name__}); BM25 fallback"


retriever = HybridRetriever()
