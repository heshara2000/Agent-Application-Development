"""Chunk and index the sample documents in a Pinecone vector index."""

from __future__ import annotations

import asyncio
import logging
import os

from dotenv import load_dotenv
from src.knowledge import chunk_documents, get_pinecone_index, load_documents

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("knowledge_assistant.ingest")


async def ingest() -> None:
    chunks = chunk_documents(load_documents())
    index = get_pinecone_index()
    if index is None:
        raise RuntimeError("Set PINECONE_API_KEY and PINECONE_INDEX_NAME before ingesting")

    namespace = os.getenv("PINECONE_NAMESPACE", "enterprise-knowledge")
    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        documents = [
            {
                "_id": chunk["id"],
                "title": chunk["title"],
                "chunk_text": chunk["text"],
                "document_id": chunk["document_id"],
                "department": chunk["department"],
                "access_level": chunk["access_level"],
                "created_date": chunk["created_date"],
                "chunk_number": chunk["chunk_number"],
            }
            for chunk in batch
        ]
        await asyncio.to_thread(
            index.documents.upsert,
            namespace=namespace,
            documents=documents,
        )
        logger.info("upserted_chunks=%d total=%d namespace=%s", len(batch), len(chunks), namespace)

    logger.info("ingestion_complete chunks=%d namespace=%s", len(chunks), namespace)


if __name__ == "__main__":
    asyncio.run(ingest())
