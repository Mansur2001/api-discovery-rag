# API Discovery RAG

Natural-language API discovery over two JSONL catalogs (`data/api_repo.no_qos.jsonl` and `data/api_repo.with_qos.jsonl`). The app embeds APIs locally with Sentence-Transformers, retrieves candidates from ChromaDB, then ranks them two ways:

- **Baseline**: cosine similarity only
- **QoS-aware**: TOPSIS over latency, throughput, availability, and similarity

A Streamlit dashboard and a FastAPI service share the same pipeline. LLM explanations are optional: any OpenAI-compatible server works, and the UI still runs in retrieval-only mode with no API key.

## Architecture

```
JSONL catalogs
    -> data_loader.py
    -> vector_store.py   (Sentence-Transformers + ChromaDB)
    -> ranker.py         (baseline + TOPSIS)
    -> llm_provider.py   (OpenAI-compatible chat completions, or retrieval-only)
    -> pipeline.py
         |-- app.py      Streamlit dashboard
         |-- api.py      FastAPI REST API
```

`llm_provider.py` talks to `/v1/chat/completions`. That covers:

- Local servers: Ollama, llama.cpp server, LM Studio
- Cloud APIs: OpenAI and other OpenAI-compatible gateways

If `LLM_BASE_URL` and API keys are unset, explanations fall back to a short retrieval-only summary.

## Quickstart (local Python)

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the dashboard (retrieval-only by default):

```bash
streamlit run app.py
```

Hosted runs should bind the platform `PORT` on all interfaces:

```bash
./start.sh
```

The first launch downloads `all-MiniLM-L6-v2` and builds `chroma_db/`. Later launches reuse the persisted index.

Start the REST API:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

Useful endpoints:

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Index status and LLM mode |
| GET | `/categories` | Dataset categories |
| GET | `/models` | Models from the configured LLM endpoint |
| GET | `/apis/{api_id}` | One API record, including QoS when present |
| POST | `/search` | Vector search + dual ranking |
| POST | `/recommend` | Search plus explanations |
| GET | `/search?query=...` | Same search via query string |

Example:

```bash
curl -s http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"weather forecast","top_k":5,"include_explanations":true}'
```

To make Streamlit call the API instead of embedding in-process:

```bash
API_BASE_URL=http://localhost:8000 streamlit run app.py
```

## Local LLMs (Ollama or llama.cpp)

Ollama:

```bash
ollama serve
ollama pull llama3.2
```

```env
LLM_MODE=auto
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
```

llama.cpp server:

```bash
./llama-server -m /path/to/model.gguf --port 8080
```

```env
LLM_BASE_URL=http://localhost:8080/v1
LLM_MODEL=local-model
```

LM Studio uses `http://localhost:1234/v1`. Local servers usually ignore the API key.

## Cloud OpenAI-compatible APIs

```env
LLM_MODE=auto
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

`LLM_API_KEY` is accepted as well and takes precedence over `OPENAI_API_KEY`. Set `LLM_BASE_URL` when the gateway is not `https://api.openai.com/v1`.

Force retrieval-only mode even if credentials exist:

```env
LLM_MODE=off
```

## Docker

```bash
cp .env.example .env
docker compose up --build
```

- Dashboard: http://localhost:8501
- API / OpenAPI docs: http://localhost:8000/docs

The dashboard container talks to the API container. The first API start indexes the catalogs into the `chroma_data` volume.

To use a host-side Ollama instance from Docker, set `LLM_BASE_URL=http://host.docker.internal:11434/v1` (Linux may need `--add-host=host.docker.internal:host-gateway`).

## Tests

```bash
pip install -r requirements.txt
pytest
```

The suite covers data loading, vector retrieval, ranking, mocked LLM provider behavior, and FastAPI endpoints. Tests use a tiny in-memory catalog and a deterministic embedding function, so they do not download models or call a live LLM.

## Configuration

See `.env.example` for the full list. The important switches are `LLM_MODE`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` / `OPENAI_API_KEY`, and optional `API_BASE_URL`.
