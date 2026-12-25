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

If Pinecone or embedding credentials are missing, or the dense search call fails, the app falls back to local BM25 and reports that retrieval mode in the activity panel. Do not put real company or customer data in this prototype's sample index.
