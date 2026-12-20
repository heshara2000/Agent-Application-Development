from __future__ import annotations

import logging
import re
from enum import Enum
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("knowledge_assistant")

app = FastAPI(title="Enterprise Knowledge Assistant", version="0.1.0")


class Role(str, Enum):
    viewer = "viewer"
    analyst = "analyst"
    administrator = "administrator"


class ChatRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=80)
    role: Role
    message: str = Field(min_length=1, max_length=4000)


class Citation(BaseModel):
    document_id: str
    title: str
    department: str
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    activity: list[str]


# Mock documents are deliberately small. Replace this list with an ingestion pipeline.
DOCUMENTS = [
    {
        "id": "INC-1042", "title": "Payment outage incident report", "department": "payments",
        "access_level": "internal", "text": "On 2025-02-14, payment requests failed after a connection pool limit was reached. The team raised the pool size and added an alert for saturation.",
    },
    {
        "id": "RUN-021", "title": "Payment service recovery runbook", "department": "payments",
        "access_level": "internal", "text": "For payment timeouts, check database connection pool saturation, inspect gateway latency, and verify the latest deployment. Escalate to the Payments on-call engineer if errors persist.",
    },
    {
        "id": "POL-008", "title": "Customer data handling policy", "department": "security",
        "access_level": "restricted", "text": "Customer personal data must only be accessed by authorized staff for a documented business purpose. Never include secrets or personal data in chat responses.",
    },
]

ROLE_CLEARANCE = {Role.viewer: {"internal"}, Role.analyst: {"internal"}, Role.administrator: {"internal", "restricted"}}


async def retrieve(message: str, role: Role, limit: int = 3) -> list[dict]:
    """Starter keyword retrieval. The async interface can later wrap hybrid Pinecone search."""
    terms = set(re.findall(r"[a-z0-9]+", message.lower()))
    allowed = ROLE_CLEARANCE[role]
    scored = []
    for doc in DOCUMENTS:
        if doc["access_level"] not in allowed:
            continue
        text = f'{doc["title"]} {doc["text"]}'.lower()
        score = sum(1 for term in terms if term in text)
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be blank.")

    activity = ["supervisor: classify request", "retrieval: searching permitted mock documents"]
    logger.info("chat_started user_id=%s role=%s", request.user_id, request.role.value)
    try:
        results = await retrieve(message, request.role)
    except Exception:
        logger.exception("retrieval_failed user_id=%s", request.user_id)
        raise HTTPException(status_code=503, detail="Knowledge search is temporarily unavailable.")

    activity.append(f"retrieval: found {len(results)} matching document(s)")
    if results:
        answer = "I found these relevant internal sources. Review the cited excerpts for the supporting details."
        citations = [Citation(document_id=d["id"], title=d["title"], department=d["department"], excerpt=d["text"]) for d in results]
    else:
        answer = "I could not find supporting information in the currently indexed mock documents. Try a more specific query."
        citations = []
    activity.append("response: returned answer with source attribution")
    logger.info("chat_completed user_id=%s citations=%d", request.user_id, len(citations))
    return ChatResponse(answer=answer, citations=citations, activity=activity)
