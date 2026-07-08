# Mimir Engine

The AI execution layer behind [**project-mimir**](https://github.com/usamatariq2000/project-mimir) —
a Python (FastAPI) service that turns any software's API into safe, permissioned, audited AI-executable
tools, and runs operator intents against real systems.

It is **not an AI wrapper.** Quality lives in the scaffolding — routing, grounding, structured
generation, an accuracy harness, approval gates, and circuit breakers — so the system runs reliably
even on a small local model (`qwen2.5:7b`). The design rules are the
[**AI Systems Engineering Doctrine** in `AGENTS.md`](AGENTS.md) (12 principles: small-model-first,
code-enforces-not-prompts, eval-driven, structured-over-parsed, retrieve-don't-stuff, ground-or-abstain, …).

## What it does

- **Ingests APIs → tools.** An OpenAPI spec *or* pasted human-written docs become callable tools
  (`GET /orders` → `get_orders()`). Undocumented APIs go through a **commissioning interview**
  (verify-before-commit): the engine infers a draft, asks targeted questions about what it's unsure of
  (base URL, destructive writes, sensitive reads, domain vocabulary), and persists only what the
  operator confirms.
- **Runs intents.** A routed agent loop (meta / action / off-topic) picks tools and executes them,
  with the model reasoning over retrieved knowledge, not the whole world.
- **Gates writes.** Any non-GET tool is held for human approval before it fires. Approvals are
  attributed to a real operator and audited.
- **Keeps secrets from the model.** Per-system credentials are Fernet-encrypted and injected only in
  the executor at call time — never in a prompt, log, or API response.
- **Knows itself and the business.** RAG over a self-knowledge corpus + per-system context/glossary,
  with a code-level grounding harness that refuses (deterministically) when it isn't grounded.
- **Is measurable.** An accuracy harness scores behavior as a number on every change — currently
  **9/9** on `qwen2.5:7b`.

## Architecture

```
app/
├── config.py         env-driven settings (the model is a deployment decision)
├── auth.py           argon2 password hashing + JWT; guards every operational endpoint
├── vault.py          Fernet-encrypted per-system credentials; injected only in the executor
├── db.py             async SQLAlchemy models: users, systems, tools, runs, audit_events (JSONB)
├── llm.py            provider-agnostic model access (LiteLLM → Ollama today, Claude/GPT by env alone);
│                     complete_json = structured generation with validate-and-repair
├── ingestion.py      spec/docs → tools → capability evaluation; commissioning (draft/clarify/commit)
├── knowledge.py      RAG: embeddings, scored retrieval, semantic router, grounding harness
├── self_knowledge.py the self-knowledge corpus (what Mimir is and does)
├── runtime.py        the agent loop, the HTTP executor, approval resolution, memory distillation
└── main.py           the HTTP surface the deck talks to
sample_api/           "Acme Commerce" — a controlled orders/payments/tickets target to operate
eval/                 the accuracy harness + scored cases (harness, ingest_check, commission_check)
```

## Run it

Requires Docker (Postgres + Redis), Python 3.13, and [Ollama](https://ollama.com) for the local LLM.

```bash
docker compose up -d                          # postgres :5433, redis :6381
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                          # dev defaults work out of the box

ollama pull qwen2.5:7b                         # chat / tool-calling model (free, local)
ollama pull nomic-embed-text                   # embeddings for RAG

# terminal 1 — the sample system Mimir will operate
uvicorn sample_api.main:app --port 8001

# terminal 2 — the engine  (NOTE: :8010, never :8000 — see AGENTS.md gotchas)
uvicorn app.main:app --port 8010
```

Without a reachable model the engine still ingests specs and returns a heuristic capability evaluation
(clearly labeled `evaluated_by: heuristic…`); agent runs and the commissioning interview need the model.

## Smoke test

Every operational endpoint requires a JWT, so register/login first and pass the token.

```bash
# 1. create an operator and capture the token
TOKEN=$(curl -s -X POST 127.0.0.1:8010/auth/register -H 'content-type: application/json' \
  -d '{"name":"You","email":"you@local","password":"secret123"}' | jq -r .token)

# 2. couple the sample system (ingestion + capability evaluation)
curl -s -X POST 127.0.0.1:8010/systems -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"name":"Acme Commerce","spec_url":"http://127.0.0.1:8001/openapi.json","base_url":"http://127.0.0.1:8001"}' | jq

# 3. run an intent through the agent (writes are held for approval)
curl -s -X POST 127.0.0.1:8010/intents -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"text":"Refund every failed payment from the last 3 days and tell me the total"}' | jq

curl -s 127.0.0.1:8010/runs  -H "authorization: Bearer $TOKEN" | jq   # execution records
curl -s 127.0.0.1:8010/audit -H "authorization: Bearer $TOKEN" | jq   # the causal chain
```

## Evals

Behavior is judged by number, not vibe. With the engine, sample API, and Ollama up:

```bash
python -m eval.harness            # intent accuracy across action/read/meta/grounding/safety → 9/9
python -m eval.ingest_check       # pasted docs → callable tools → 5/5
python -m eval.commission_check   # verify-before-commit onboarding flow → 13/13
```

Re-run these after any change to the agent — a change that touches the runtime without keeping the
harness green is incomplete.

## Tech

Python 3.13 · FastAPI · SQLAlchemy 2 (async) · Postgres 16 (JSONB) · LiteLLM · Ollama
(`qwen2.5:7b`, `nomic-embed-text`) · argon2 · PyJWT · cryptography (Fernet) · httpx.
The model is provider-agnostic — swap `LLM_MODEL` in `.env` to move to Claude/GPT with no code change.

## License

Not yet licensed — all rights reserved by the author for now.
