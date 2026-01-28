# Telegram RAG — Local Retrieval with Google AI Studio

This project builds a local retrieval-augmented generation (RAG) pipeline over Telegram JSON data. It embeds each message, stores a cosine-ready index, retrieves relevant docs for a query, and generates grounded answers using Gemini 2.0 Flash.

## Overview
- Ingests a JSON array file (har.json).
- Cleans data (converts empty strings to null) to avoid skewed stats or noisy tags.
- Composes a single “document” per message, embedding the message text enriched with metadata-like tags.
- Stores a local embedding matrix and the corresponding records.
- Retrieves top-k by cosine similarity and uses those docs as context for answer generation.

## 1) Chunking Method (What is embedded per message)
- Each message is embedded as a single chunk (no splitting). The composed text includes:
  - The original `data_text` if present.
  - `source_title` and `source_region_title` if present.
  - Tags from `data_topics`, `data_keywords`, and `hashtags` (flattened into a space-joined string).
- Composition logic (simplified):
  - Concatenate the above parts with newlines.
  - Omit any empty strings (these are converted to null during cleaning).
- Rationale:
  - Including topics/keywords/hashtags boosts semantic recall during embedding.
  - Keeping a single chunk per message preserves message-level granularity and reduces cost.

## 2) Search Method
 Embeddings: `text-embedding-001` via Google AI Studio.
 Query embedding: same model with task type `retrieval_query`.
  - All vectors are L2-normalized; similarity computed via dot product `X @ q`.
  - Top-k indices selected by descending score.
- Index artifacts:
  - `index/embeddings.npy` — the normalized embedding matrix.
  - `index/records.json` — the corresponding per-message records.

## 3) Metadata Utilization
  - Use `text-embedding-001` with task type `retrieval_document`.
  - `source_title` and `source_region_title` are inserted alongside `data_text` as part of the composed document.
  - `data_topics`, `data_keywords`, and `hashtags` are flattened and appended as tags.
- In generation prompt:
  - Each context doc is included with its `source_title` and `data_url` for transparency.
- In retrieval scoring:
  - Metadata is not separately scored; it influences retrieval indirectly by being present in the embedded text.

## 4) Prompt to Gemini 2.0 Flash
The answer generation uses a grounded prompt constructed from the retrieved docs:

```text
You are a helpful assistant. Use ONLY the provided documents to answer the question. Cite specific docs (Doc 1, Doc 2, ...) when relevant. If the answer isn't in the docs, say so.

[Doc 1] source: <source_title> | url: <data_url>
<data_text snippet>

[Doc 2] source: <source_title> | url: <data_url>
<data_text snippet>

...

Question: <query>
Answer:
```

Model: `gemini-2.0-flash` via the GenerativeModel interface.

## Pipeline: Step by Step
1. Load JSON array (messages) from har.json.
2. Clean data:
   - Convert empty strings (`""`) to null.
   - Drop empty items from lists.
3. Compose per-message document text:
   - `data_text` + `source_title` + `source_region_title` + flattened `data_topics` + `data_keywords` + `hashtags`.
4. Embed documents:
   - Use `text-embedding-004` with task type `retrieval_document`.
   - Collect embeddings (fallback to zero vector on errors with logged warnings).
5. Build local index:
   - L2-normalize embeddings; store `embeddings.npy` and `records.json` in `index/`.
6. Query retrieval:
   - Embed query via `text-embedding-004` (`retrieval_query`).
   - Compute top-k cosine matches and print ranked results with source/time/url snippet.
7. Answer generation:
   - Pass top-k context docs into the grounded prompt.
   - Generate an answer using `gemini-2.0-flash`; print the answer and list of context docs.
8. Logging:
   - Structured logs written to `rag.log` and console; includes build/query/ask steps and counts.

## CLI Usage
- Build index:
  - `python local_rag_search.py build --input har.json --out-dir index --log-file rag.log`
- Query retrieval:
  - `python local_rag_search.py query --index-dir index --q "your question" --k 5 --log-file rag.log`
- Generate answer:
  - `python local_rag_search.py ask --index-dir index --q "your question" --k 5 --log-file rag.log`

Environment:
- For local CLI: `.env` must contain `GOOGLE_AI_STUDIO_API_KEY`.
- For Streamlit apps: use server-side secrets (Streamlit Cloud or `.streamlit/secrets.toml`).

## Design Notes
- Cleaning: Empty strings are converted to null across fields before processing, preventing empty metadata values from polluting embeddings.
- Retrieval: Cosine similarity over normalized vectors is simple and efficient for local top-k; `NearestNeighbors` can be used as an alternative.
- Transparency: Each context doc cited with source and URL in the prompt for traceability.

## Suggested Next Steps
- Chunking for long texts:
  - Split `data_text` into smaller segments (e.g., 512–1024 tokens) and embed each.
  - Keep per-message metadata tags at chunk-level to maintain context.
- Hybrid retrieval:
  - Combine semantic (embeddings) with keyword/BM25 to improve precision.
- Metadata filters:
  - Filter by `source_region_title`, `source_title`, `data_original_type` before retrieval for targeted queries.
- Reranking:
  - Apply a cross-encoder or generative reranker on the top 50 to improve final k.
- Better citation formatting:
  - Include short titles and timestamps in the prompt; return structured citations in output.
- Evaluation:
  - Build a small benchmark of queries with expected sources; measure precision@k and answer faithfulness.
- Caching & cost control:
  - Cache embeddings and query vectors; batch embed on build.
- SDK migration:
  - Migrate to `google.genai` when convenient to stay on a supported SDK.

## Repo Structure
- `local_rag_search.py` — CLI for build/query/ask.
- `requirements.txt` — dependencies.
- `index/` — saved embedding matrix and records after build.
- `rag.log` — logs for all CLI commands.

## Deployment (Streamlit Cloud)
- Add these secrets in Streamlit Cloud (or copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` locally and fill values):

  - `GOOGLE_AI_STUDIO_API_KEY`: Gemini API key
  - `QDRANT_URL`: your Qdrant Cloud endpoint
  - `QDRANT_API_KEY`: Qdrant API key (if required)
  - `QDRANT_COLLECTION`: collection name (e.g., `telegram_posts`)
  - Minimal access gate (recommended):
    - `APP_PASSWORD`: single shared password required to use the app
  - Optional multi-user auth:
    - `AUTH_NAMES`: array of full names
    - `AUTH_USERNAMES`: array of usernames
    - `AUTH_HASHED_PASSWORDS`: array of bcrypt hashes
    - `AUTH_COOKIE_NAME`, `AUTH_SIGNATURE_KEY`, `AUTH_COOKIE_EXPIRY_DAYS`

### Generating hashed passwords
Use this snippet to generate bcrypt hashes for your passwords, then paste them into secrets:

```python
import streamlit_authenticator as stauth
plain_passwords = ["password_for_alice", "password_for_bob"]
hashed = [stauth.Hasher.hash(p) for p in plain_passwords]
print(hashed)
```

### Secure defaults in the apps
- The apps do not expose API keys in the UI; they read from secrets/env only.
- Basic auth is enforced via `streamlit-authenticator`.
- Qdrant endpoint and keys come from secrets; no client-side leakage.

### Launch (Streamlit Cloud)
- Choose the app entrypoint:
  - Local index app: `app.py`
  - Qdrant-backed app: `app_qdrant.py`
- Ensure the corresponding secrets are configured, then deploy.

### Step-by-step Remote Deploy (Cloud)
1. Push your repo/branch with all changes.
2. In Streamlit Cloud, create a new app. Select the repo, branch, and entry file (prefer [app_qdrant.py](app_qdrant.py)).
3. Open the app’s Settings → Secrets and add:
   - `APP_PASSWORD`, `GOOGLE_AI_STUDIO_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`.
4. Deploy. Colleagues will enter the `APP_PASSWORD` in the browser; API keys remain server-side.

### Local environment (without secrets.toml)
The apps also accept AUTH_* via environment variables (CSV or JSON array strings). Example (PowerShell):

```powershell
$env:AUTH_NAMES = "Alice Doe,Bob Smith"
$env:AUTH_USERNAMES = "alice,bob"
$env:AUTH_HASHED_PASSWORDS = "$2b$12$HASH_FOR_ALICE,$2b$12$HASH_FOR_BOB"
$env:GOOGLE_AI_STUDIO_API_KEY = "YOUR_GEMINI_API_KEY"
$env:QDRANT_URL = "https://YOUR-CLUSTER.qdrant.tech"
$env:QDRANT_API_KEY = "YOUR_QDRANT_API_KEY"
$env:QDRANT_COLLECTION = "telegram_posts"
```

Or keep secrets in `.env` (apps call `load_dotenv()`):

```env
APP_PASSWORD=your_shared_password
GOOGLE_AI_STUDIO_API_KEY=your_gemini_key
QDRANT_URL=https://YOUR-CLUSTER.qdrant.tech
QDRANT_API_KEY=your_qdrant_key
QDRANT_COLLECTION=telegram_posts
```

Run locally:

```powershell
C:\Users\user\Desktop\telegram_rag\.venv\Scripts\python.exe -m streamlit run app_qdrant.py
```

### Uploading Vectors to Qdrant
After building the local index, upload to Qdrant:

```powershell
C:\Users\user\Desktop\telegram_rag\.venv\Scripts\python.exe qdrant_upload.py --index-dir index --collection telegram_posts --recreate
```

### Alternatives
- Hugging Face Spaces:
  - Create a Streamlit Space, connect the repo or upload code, set the same Secrets.
- Render / Docker:
  - Deploy with env vars and command:

```bash
streamlit run app_qdrant.py --server.port $PORT --server.headless true
```

### Security Notes
- Prefer `APP_PASSWORD` for simple access gating; multi-user auth available but optional.
- Keep keys in server-side Secrets or `.env`; never paste API keys into the browser.
- Limit GitHub access to “Only select repositories” when connecting Streamlit Cloud.
