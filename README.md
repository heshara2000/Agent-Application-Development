# Enterprise Knowledge Assistant prototype

Architecture diagrams and the request lifecycle are documented in [docs/architecture.md](docs/architecture.md).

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

The API maps the `viewer`, `analyst`, and `administrator` demo accounts to roles on the server. Set their passwords in `.env`; the example values are for local assessment demos only. The browser sends the username and password with each chat request, and the backend decides the role rather than trusting a role sent by the UI. Viewer and analyst can search internal documents; administrator can also retrieve restricted documents. Analyst and administrator can run the Python analysis tool; viewers receive an explicit denial for analytics requests. MCP tools are not implemented yet. The token bucket is per account and configurable with `RATE_LIMIT_CAPACITY` and `RATE_LIMIT_REFILL_PER_MINUTE`. It is in-memory and resets when the API process restarts, which is suitable for this single-process prototype but not a multi-instance deployment.

## Conversation memory

Conversation memory lets a user ask a follow-up such as “How did they fix it?” after asking “What caused the payment outage?” The app keeps enough of the earlier exchange to understand what “they” and “it” mean.

### What happens on each turn

1. When the Streamlit page starts a chat, it creates a random `session_id` and keeps it in `st.session_state`. That state survives the normal reruns Streamlit performs while the same browser page is open.
2. Streamlit sends the same `session_id`, the selected username, and the new message to `/chat/stream` each time. Switching demo usernames creates a fresh session ID and clears the messages shown in that page.
3. The API builds a memory key from the username and session ID. For example, `viewer:9f...` identifies one viewer's conversation. The API loads that key's recent messages from the `SessionMemory` dictionary before starting the LangGraph workflow.
4. The graph's memory node reports how many earlier messages were loaded. For a short follow-up containing words such as “it”, “they”, “that”, or “what about”, retrieval adds up to the last two user questions to the current search query. This helps Pinecone find the right documents again.
5. The answer model receives the recent conversation as reference context, along with the documents retrieved for this turn. Conversation history can clarify what a follow-up refers to, but it is not treated as factual evidence. The answer must still be grounded in retrieved documents and pass citation validation.
6. After the graph finishes, the API saves the current user question and assistant answer under the same key. The agent activity shows the number of prior messages loaded and confirms when the turn was stored.

### Limits and where the history lives

`SessionMemory` is a Python dictionary in the API process; it does not write history to Pinecone, a file, or a database. It is therefore temporary: restarting Uvicorn clears it, and a different API process cannot see it. The current demo keeps at most `MEMORY_MAX_MESSAGES` messages per account/session (default 12, meaning up to six user/assistant exchanges), expires a session after one hour without activity, and caps the number of sessions at 1,000 by removing the least recently updated one when full. These values are configured in `src/api.py`; the message limit can be changed in `.env` with `MEMORY_MAX_MESSAGES`.

The in-memory lock protects dictionary updates when requests overlap. It does not make this storage durable or shared across multiple API workers. A production deployment that needs history after restarts or across workers should replace `SessionMemory` with a persistent store and define retention and deletion rules.

### Try it

Keep the same browser page and demo account, then ask these questions in order:

```text
What caused the payment outage?
How did they fix it?
```

On the second turn, the activity should say that prior messages were loaded. Its retrieval uses the earlier user question to interpret the follow-up, while the final factual answer is supported by freshly retrieved evidence. Opening a new browser session, changing the account, or restarting the API gives you a new/empty history.

## Tool calling and role checks

The graph exposes two traced tools. The `knowledge_search_tool` runs for chat requests and searches within the access levels assigned to the authenticated role. The supervisor flags simple structured-analysis requests such as “how many”, “count”, or “breakdown”. For analyst and administrator roles, the graph then calls `python_analysis_tool` on the retrieved results. That tool deduplicates chunks by source document ID, counts incident reports and documents by department, and finds the date range. For count requests, the graph formats the computed result directly and validates its source IDs, avoiding a second model call that could omit citations.

Viewers may use knowledge search but cannot run the analysis tool. A viewer's analytics request ends with a visible authorization denial. Tool start/completion, retrieval mode, counts, and authorization decisions appear in the live activity panel and in LangSmith traces. This Python tool performs basic metadata analysis; it does not determine incident root causes. MCP remains a lower-priority follow-up from the assessment and is not implemented in this prototype yet.

To try it, sign in as `analyst` and ask: `How many incident reports and unique documents were found for payment outages?` Then ask the same question as `viewer` and confirm the analytics tool is denied.

The Streamlit client uses `/chat/stream` to show graph progress while it runs. The final answer is emitted in chunks after citation validation completes. This keeps unverified text out of the UI; streaming makes progress visible but does not reduce provider or research latency. The configured token bucket still limits burst requests per account.

## Guardrails

The API validates message length and rejects a small set of instruction-override and secret-extraction patterns. Retrieved chunks are rechecked for role access and malformed fields; chunks matching the same instruction-like patterns are excluded from model context. Generated answers must cite document IDs from the retrieved set or the API returns source excerpts instead. These are prototype, pattern-based checks and should be expanded with a broader security evaluation before production use.
