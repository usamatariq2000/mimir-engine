# Mimir Engine

The AI execution layer behind [project-mimir](../project-mimir) — a Python
(FastAPI) service that converts APIs into AI-executable tools and runs
operator intents against real systems, with everything audited.

## Architecture

```
app/
├── config.py     env-driven settings (model choice is deployment config)
├── db.py         Postgres models: systems, tools, runs, audit_events (JSONB)
├── llm.py        provider-agnostic model access (LiteLLM → Ollama today,
│                 Claude/GPT tomorrow, by env var alone)
├── ingestion.py  7.1 + 7.2 + 7.7 — spec → tools → capability evaluation
│                 (individual purposes, JOINT capabilities, risks)
├── runtime.py    7.5 + 7.6 + 7.8 — the agent loop, the executor, the audit
└── main.py       the HTTP surface the deck talks to
sample_api/       Acme Commerce — controlled orders/payments/tickets target
```

Writes are gated behind `permission: approval` by default. The model never
sees credentials — the executor injects them (vault lands in Phase 2, along
with the ARQ/Redis job queue for horizontally-scaled executions; the compose
file already ships Redis for it).

## Run it

```bash
docker compose up -d                       # postgres :5433, redis :6380
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# terminal 1 — the sample system Mimir will operate
uvicorn sample_api.main:app --port 8001

# terminal 2 — the engine
uvicorn app.main:app --port 8000
```

### Local LLM (free)

```bash
brew install ollama
ollama pull qwen2.5:7b        # strong small tool-calling model
```

Without a model the engine still ingests specs and produces a heuristic
capability evaluation (clearly labeled); agent runs require the model.

## Smoke test

```bash
# couple the sample system (ingestion + capability evaluation)
curl -s -X POST localhost:8000/systems -H 'content-type: application/json' \
  -d '{"name":"Acme Commerce","spec_url":"http://127.0.0.1:8001/openapi.json","base_url":"http://127.0.0.1:8001"}' | jq

# run an intent through the agent (needs Ollama)
curl -s -X POST localhost:8000/intents -H 'content-type: application/json' \
  -d '{"text":"Refund every failed payment from the last 3 days and tell me the total"}' | jq

curl -s localhost:8000/runs | jq          # execution records
curl -s localhost:8000/audit | jq         # the causal chain
```
