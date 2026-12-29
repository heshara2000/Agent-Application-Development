# Architecture

This diagram shows the current prototype: the ingestion path that prepares the knowledge index and the online path that answers a chat request. Mermaid renders the diagrams in GitHub and compatible Markdown viewers.

## Online request and answer flow

```mermaid
flowchart LR
    Browser[Streamlit chat UI<br/>session ID and live activity] -->|POST /chat/stream| API[FastAPI<br/>validate request, authenticate, rate limit]
    API --> Graph[LangGraph assistant workflow]

    subgraph Workflow[LangGraph workflow]
        Graph --> Supervisor[Supervisor<br/>classify request]
        Supervisor --> Memory[Memory node<br/>use context loaded into graph state]
        Memory --> Search[Knowledge search tool<br/>hybrid retrieval]
        Search --> RetrievedCheck[Validate retrieved fields,<br/>role access, and instruction-like text]
        RetrievedCheck --> Route{Request type<br/>and authenticated role}

        Route -->|Focused knowledge question| Response[Response node<br/>grounded answer generation]
        Route -->|Broad research question| Research[RLM-style research node<br/>Python batching and bounded sub-agent calls]
        Research --> Response

        Route -->|Analytics; analyst or administrator| Analysis[Python analysis tool<br/>deduplicate and count retrieved documents]
        Analysis --> AnalysisAnswer[Format computed result<br/>and validate source IDs]
        Route -->|Analytics; viewer| Denied[Return analytics access denial]
    end

    Search -->|Dense + BM25 search| Pinecone[(Pinecone document index)]
    Search -.->|Fallback if unavailable| LocalBM25[In-process BM25 index]
    Response --> OpenAI[OpenAI Responses API]
    Research --> OpenAI
    OpenAI --> CitationCheck[Validate answer citations<br/>against retrieved source IDs]
    CitationCheck -->|Valid| Browser
    CitationCheck -->|Invalid or model unavailable| Excerpts[Return retrieved source excerpts]
    Excerpts --> Browser
    AnalysisAnswer --> Browser
    Denied --> Browser

    SessionMemory[(In-process session memory<br/>account + session ID, bounded TTL)] -.->|loaded history| Memory
    API -.->|load and save each completed turn| SessionMemory

    LangSmith[LangSmith tracing<br/>graph, nodes, retrieval, tools, answer generation]
    Graph -.-> LangSmith
    Search -.-> LangSmith
    Analysis -.-> LangSmith
    Research -.-> LangSmith
```

## Document ingestion

```mermaid
flowchart LR
    JSON[data/documents.json<br/>mock enterprise documents] --> Chunk[Chunk text and preserve metadata]
    Chunk --> Metadata[Document ID, department,<br/>access level, date, chunk number]
    Metadata --> Ingest[src.ingest<br/>async batched document upserts]
    Ingest --> Namespace[(Pinecone namespace<br/>enterprise-knowledge)]
    Namespace --> SearchTool[Knowledge search tool]
    SearchTool --> Fuse[Dense embedding + BM25<br/>reciprocal rank fusion]
    Fuse --> Results[Ranked chunks with source IDs]
```

## Request lifecycle

1. Streamlit keeps a random session ID for the active browser session and sends it with each request. The API authenticates the demo account, derives its role on the server, validates the message, and checks the per-user token bucket.
2. Before starting the graph, the API loads prior messages for this account and session into graph state. The supervisor classifies the request; the memory node reports the available context. The knowledge search tool queries Pinecone using dense and BM25 searches, fuses rankings, applies access filtering, and falls back to local BM25 if Pinecone is unavailable.
3. Retrieved results are checked again in the API. Focused questions go to response generation. Broad questions use bounded Python batching and traced sub-agent calls. Count-style analytics requests go to the Python analysis tool for analyst/admin roles; viewer analytics requests are denied.
4. Model-generated answers are checked for citations that belong to the retrieved source set. If generation fails or citations do not validate, the UI receives the matching source excerpts. Python analytics responses are formed from computed values and checked against the retrieved IDs.
5. The completed exchange is stored in the in-process session memory. Session memory and rate limiting are local to one API process and reset when it restarts.

## Current scope

- The MCP server/tool is not implemented yet; the assessment lists it as a low-priority item.
- Authentication, rate limiting, and conversation memory are in-process prototype implementations. They are not shared across multiple API workers.
- The research route is a bounded RLM-style demonstration. Its Python batching and sub-agent analysis do not recursively traverse an unlimited document collection.
