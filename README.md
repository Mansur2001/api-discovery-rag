# API Discovery RAG

Natural-language API discovery over two JSONL catalogs (`data/api_repo.no_qos.jsonl` and `data/api_repo.with_qos.jsonl`). The hosted app uses an in-memory BM25 index, then ranks results two ways:

- **Baseline**: retrieval similarity only
- **QoS-aware**: TOPSIS over latency, throughput, availability, and similarity

A FastAPI service serves both the JSON API and a browser dashboard at `/` that follows the original Streamlit layout: sidebar search, baseline vs QoS columns, result cards, and pagination. The original Streamlit UI remains available locally with `streamlit run streamlit_app.py`. LLM explanations are optional: any OpenAI-compatible server works, and search still runs with no API key.

## Architecture

```
JSONL catalogs
    -> data_loader.py
    -> retrieval.py      (BM25 by default; Chroma when local extras are installed)
    -> ranker.py         (baseline + TOPSIS)
    -> llm_provider.py   (OpenAI-compatible chat completions, or retrieval-only)
    -> pipeline.py
         |-- api.py            FastAPI dashboard + REST API
         |-- streamlit_app.py  optional local Streamlit UI
```

## Hosted / lightweight install

Python 3.11+ is required. The base install is enough for the FastAPI dashboard:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 for the dashboard. Useful endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/` | Browser dashboard |
| GET | `/health` | Catalog status, retrieval backend, and LLM mode |
| GET | `/categories` | Dataset categories |
| GET | `/backends` | Available retrieval backends |
| GET | `/models` | Models from the configured LLM endpoint |
| GET | `/apis/{api_id}` | One API record, including QoS when present |
| POST | `/search` | Retrieval + dual ranking |
| POST | `/recommend` | Search plus explanations |
| GET | `/search?query=...` | Same search via query string |

```bash
curl -s http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"weather forecast","top_k":5,"include_explanations":true}'
```

## Local Streamlit + Chroma

```bash
pip install -r requirements-local.txt
RETRIEVAL_BACKEND=chroma streamlit run streamlit_app.py
```

The first Chroma launch downloads `all-MiniLM-L6-v2` and builds `chroma_db/`.

To make Streamlit call the API instead of retrieving in-process:

```bash
API_BASE_URL=http://localhost:8000 streamlit run streamlit_app.py
```

## Local LLMs (Ollama or llama.cpp)

```env
LLM_MODE=auto
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
```

llama.cpp server: `LLM_BASE_URL=http://localhost:8080/v1`. LM Studio: `http://localhost:1234/v1`.

## Azure OpenAI

Azure OpenAI and Azure AI Foundry work through the current OpenAI-compatible v1 API. Use the deployment name as the model.

```env
LLM_MODE=auto
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
```

The app sends the key as both `api-key` and `Authorization: Bearer`. Search and ranking still work if these values are missing.

## Vercel AI Gateway

The connected Vercel account can issue an AI Gateway key. The app calls the OpenAI-compatible endpoint at `https://ai-gateway.vercel.sh/v1`.

```env
LLM_MODE=auto
AI_GATEWAY_API_KEY=...
LLM_MODEL=openai/gpt-4o-mini
```

## Cloud OpenAI-compatible APIs

```env
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

`LLM_API_KEY` takes precedence over `OPENAI_API_KEY`. Set `LLM_MODE=off` to force retrieval-only mode.

## Docker

```bash
docker compose up --build
```

- Dashboard / API: http://localhost:8000
- Optional Streamlit UI: http://localhost:8501

## Tests

```bash
pip install -r requirements-local.txt
pytest
```

The suite covers data loading, BM25 retrieval, optional Chroma retrieval, ranking, mocked LLM provider behavior, the dashboard page, and FastAPI endpoints.

## Configuration

See `.env.example`. Important switches: `LLM_MODE`, `AI_GATEWAY_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` / `OPENAI_API_KEY`, `RETRIEVAL_BACKEND`, and optional `API_BASE_URL`.
