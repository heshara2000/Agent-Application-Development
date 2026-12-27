# Enterprise Knowledge Assistant prototype

## Hybrid retrieval setup

The app chunks `data/documents.json`, runs Pinecone BM25 and integrated dense embedding searches, and combines their rankings with reciprocal rank fusion. Results are filtered by the user's allowed access level and retain their document IDs for citations. A local BM25 index is used if Pinecone is not configured or unavailable.

1. Install dependencies in the project virtual environment:

   ```powershell
   .\ve2\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY` and `PINECONE_API_KEY`. Keep `.env` private; it is ignored by Git. `OPENAI_MODEL` is used for answer generation. Pinecone's configured `chunk_text` field provides integrated embeddings for indexing and semantic search.

3. Create the Pinecone serverless index, then wait until it is ready:

   ```powershell
   python -m src.create_index
   ```

   The index name, cloud, and region come from `.env`. The script creates a document index with full-text search and integrated dense embedding fields.

4. Chunk, embed, and upload the sample documents:

   ```powershell
   python -m src.ingest
   ```

5. Start the API and UI in separate PowerShell windows:

   ```powershell
   uvicorn src.api:app --reload
   ```

   ```powershell
   streamlit run src/ui.py
   ```

If Pinecone credentials are missing or Pinecone search fails, the app falls back to local BM25 and reports that retrieval mode in the activity panel. Do not put real company or customer data in this prototype's sample index.

## LangSmith tracing

Set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` in `.env`, then restart the API. LangGraph records the graph run and node transitions; explicit retriever and answer-generation spans make those steps easy to inspect. Traces include the mock query, retrieved excerpts, and generated answer.

## Bounded research (RLM-style)

Broad prompts containing signals such as “summarize”, “recurring”, “compare”, or “trend” take a separate graph route. The supervisor retrieves up to eight chunks, Python groups them into batches of three, a traced batch-analysis subtask reviews each group, and the response node aggregates the findings against the original source excerpts. The answer prompt requires multiple distinct incident IDs before calling a cause recurring.

## Demo authentication and rate limit

The API maps the `viewer`, `analyst`, and `administrator` demo accounts to roles on the server. Set their passwords in `.env`; the example values are for local assessment demos only. The browser sends the username and password with each chat request, and the backend decides the role rather than trusting a role sent by the UI. Viewer and analyst can search internal documents; administrator can also retrieve restricted documents. Analytics and MCP tools are not implemented yet. The token bucket is per account and configurable with `RATE_LIMIT_CAPACITY` and `RATE_LIMIT_REFILL_PER_MINUTE`. It is in-memory and resets when the API process restarts, which is suitable for this single-process prototype but not a multi-instance deployment.

The Streamlit client uses `/chat/stream` to show graph progress as it runs and stream the final answer text as the model generates it. A streamed interface makes progress visible; it does not reduce provider or research latency. The configured token bucket still limits burst requests per account.
