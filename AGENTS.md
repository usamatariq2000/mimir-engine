# Mimir Engine — agent instructions

The Python execution layer behind the Mimir product. The front-end lives in the sibling
repo `../project-mimir` (Next.js; read its `PROJECT_SCOPE.md` for the full product vision).
This service converts APIs into AI-executable tools and runs operator intents against real
systems, with an append-only audit trail.

## RULE 0 — AI Systems Engineering Doctrine (read first, enforced)

**This is not an AI wrapper. The scaffolding carries the quality, not the model.** Every
change to `runtime.py`, `knowledge.py`, `ingestion.py`, or any prompt MUST uphold these
principles. They are the industry's proven-but-still-cutting-edge techniques for building
reliable agentic systems on top of *any* model — including a small local one.

1. **Small-model-first (capability floor).** Design and test against the weakest model
   (`qwen2.5:7b`). If it works there, a stronger model is a free upgrade — never the
   prerequisite. If a feature only works on a frontier model, the design is wrong: decompose,
   constrain, verify, or route until the floor model handles it. Model IQ never patches a
   design gap.
2. **Code enforces; prompts request.** Hard guarantees — safety, grounding, permissions,
   output shape — live in deterministic code (harnesses), never in a prompt the model can
   ignore. A prompt is a suggestion; a harness is a law. (See `_route_and_run` grounding gate,
   approval hold, repeat-call dedup.)
3. **Eval-driven development (non-negotiable).** No change to the agent ships without running
   `python -m eval.harness`. Behavior is a measured number, not a vibe. Every new capability
   gets a harness case; every fixed bug gets a regression case. Report the score in the commit.
4. **Structured over parsed.** Prefer constrained/validated generation. When you must read
   model output, validate it against a contract and **repair-or-refuse** — never trust free
   text. (See `llm.complete_json` validate-and-repair.)
5. **Retrieve, don't stuff.** Context is scarce and curated: RAG top-k + distilled memory +
   business context, token-bounded. A small model drowns in irrelevant context — relevance
   beats volume. Cost stays flat as knowledge grows.
6. **Route and decompose.** Classify intent (meta / action / offtopic) and break complex work
   into small, individually-verifiable steps. A narrow, well-scoped prompt outperforms a broad
   one on a small model by a wide margin.
7. **Verify before commit.** Risky outputs and mutating actions pass a gate — self-check or
   human approval — before they take effect. Generate → verify → act, never generate → act.
8. **Ground or abstain.** The system knows what it doesn't know. Below the confidence floor it
   refuses or asks, in code. Calibrated honesty always beats a confident guess.
9. **Fail safe with circuit breakers.** Bounded loops, stall detection, dedup, idempotent
   execution, timeouts. The runtime degrades honestly and never runs away.
10. **Observability is the audit trail.** Every decision — route, retrieval hit, tool call,
    verdict — is logged immutably. You cannot improve what you cannot trace.
11. **Provider-agnostic, model-swappable.** All model access via `llm.py`; the model is a
    config value. Upgrades and fallbacks are env changes, never code changes.
12. **Grow the knowledge.** The system learns from use (memory distillation, execution
    learnings, human confirmation). It deepens over time; it is not frozen at build.
13. **AI understands; code validates — never hard-code other people's conventions.** Anything
    that VARIES across external APIs — how an HTTP method is spelled or abbreviated (DEL, remove,
    destroy), path-param style (`:id`, `<id>`, `{id}`), naming schemes, which response field is
    the token, what a domain term means — is UNDERSTANDING, and understanding is the model's job.
    Code's job is the opposite: hold the small fixed set of things we can actually execute (the
    HTTP methods, the vault auth schemes) and **validate the AI's normalized output against that
    set**, then store it. Do NOT write regexes, alias maps, or keyword tables that try to guess or
    translate a doc's conventions — that never scales, because every API is documented differently
    (some clean, some messy). This platform ingests *all kinds* of APIs; the only global solution
    is the model reading and normalizing, with code enforcing and persisting. **Heuristic:** if a
    feature is drifting toward excessive branching to cope with input variety, that is the signal
    to move the work into the model (a better prompt), not to add more code. Put the variety in the
    prompt; keep code deterministic and convention-free.

**Enforcement:** a change that touches the agent and does not (a) keep the harness green and
(b) state which principles it upholds is incomplete. When in doubt, prefer a deterministic
harness over a cleverer prompt. **Never reintroduce code that parses/guesses external-API
conventions (see #13) — that has been explicitly rejected.**

### Deliberately NOT building (and why) — validated 2026-07-07

A "reference architecture" for this problem circulates online (13-step index pipeline, then a
10-component operating layer, then a 7-agent multi-agent org, plus a graph DB and an event
bus). It is a good map of a *mature* platform's end-state and a bad plan for *now*. We reject
these as premature, in scope-order:

- **Multi-agent orchestration** (coordinator + specialist sub-agents). Each hop multiplies
  latency and failure surface; a 7B local model cannot reliably coordinate copies of itself.
  A single routed loop with circuit breakers (Doctrine #6, #9) is more robust at the capability
  floor. This is already out of scope in `PROJECT_SCOPE.md` — keep it there.
- **Code-AST indexing** (tree-sitter/ts-morph/symbol tables/call graphs). That is how a *coding
  assistant* understands a repo. Mimir operates *running software through APIs* — our semantic
  layer is the OpenAPI spec + capability evaluation + business glossary (`ingestion.py`), not
  parsed source. Don't import a code-intelligence stack; it solves a problem we don't have.
- **A graph DB now** (Neo4j/Memgraph). With one API and a handful of business objects, RAG +
  router + grounding floor covers it. A relationship graph earns its place only when an eval
  shows retrieval is missing cross-object joins — then, and not before.
- **Bumping the model to buy quality.** Advice that says "use a 32B if your hardware allows"
  violates Doctrine #1 and the founder's explicit constraint (run flawlessly on the 7B). Quality
  lives in the scaffolding; the model is a swappable config value (#11).

The one thing that "reference architecture" omits is the thing that actually separates a system
from a demo: **an eval loop.** Ours (`eval/harness.py`) already caught a real bug. Any grand
architecture with no scorecard is a diagram, not a system (Doctrine #3).

**Worth borrowing from it (in-scope, later):** (a) role-scoped *authorization* — the agent
should inherit the operator's permissions, so a tool is unreachable if the operator lacks the
right (we have authN + operator stamping, not yet authZ); (b) an explicit memory taxonomy —
static (docs/specs) / dynamic (conversation) / operational (recent runs) / organizational
(business entities) — cleaner than our single distilled-memory pool. Both are queued in Next
steps; adopt only behind a harness case.

## Architecture map

| File | Scope component | Responsibility |
|---|---|---|
| `app/config.py` | — | env-driven settings; the LLM is a deployment decision |
| `app/auth.py` | 7.4 | argon2 password hashing + stateless JWT; `current_user` dependency guards every operational endpoint |
| `app/vault.py` | 7.4 | Fernet-encrypted per-system credentials; `injection_for` builds auth headers for the executor. Schemes: bearer, api_key, basic (OAuth2 client-creds next) |
| `app/db.py` | 7.3, 7.8 | SQLAlchemy async models: `systems`, `tools`, `runs`, `audit_events` (JSONB) |
| `app/llm.py` | 7.5 | ALL model access via LiteLLM. `complete_json` = structured generation (Ollama json mode) + validate-and-repair (Doctrine #4). Never call a provider SDK directly |
| `app/ingestion.py` | 7.1, 7.2, 7.7 | OpenAPI spec → tool defs (`ingest_spec`) OR pasted docs → tool defs (`infer_from_doc`, structured+validated); capability evaluation (+ business context/glossary via `context_block`); heuristic fallback |
| `app/knowledge.py` | 7.7 | RAG: embeddings, chunk store, scored retrieval, semantic router, GROUNDING HARNESS |
| `app/self_knowledge.py` | 7.7 | The full self-knowledge corpus (~44 chunks): every frontend page/button/design feature + backend capability. Edit here, then POST /knowledge/reindex |
| `app/runtime.py` | 7.5, 7.6, 7.8 | agent loop (tool-calling, max `max_agent_steps`), HTTP executor, audit writes |
| `app/main.py` | — | FastAPI surface: `/health`, `/systems`, `/intents`(+`/stream`), `/runs` (+approve/deny/resolve-stream), `/audit` |
| `sample_api/main.py` | — | Acme Commerce: the controlled dev target (orders/payments/tickets, reseeds on boot) |

## Run book

```bash
docker compose up -d                                   # postgres :5433, redis :6381
source .venv/bin/activate                              # python3 -m venv .venv; pip install -r requirements.txt
uvicorn sample_api.main:app --port 8001                # terminal 1
uvicorn app.main:app --port 8010                       # terminal 2
ollama serve & ollama pull qwen2.5:7b                  # local LLM (free)
```

Smoke test commands are in `README.md`. The front-end deck auto-detects the engine at
`http://127.0.0.1:8010` (override with `NEXT_PUBLIC_ENGINE_URL` in the web repo).

## Machine gotchas (this dev machine)

- **Do NOT bind :8000** — Docker squats `*:8000` on IPv6, and `localhost` resolves to `::1`,
  so requests silently hit the wrong server. Engine runs on **:8010**; always curl `127.0.0.1`.
- Ports 5432/6379/6380 were taken → compose maps postgres **:5433**, redis **:6381**.
- First LLM call after idle cold-loads the 4.7GB model (~20s). The `available()` probe uses a
  30s timeout for this reason; warm with a tiny `/api/generate` call if tests are flaky.

## Invariants — do not regress these

1. **Writes are gated AND enforced**: any non-GET tool gets `permission: "approval"` at
   ingestion, and the runtime pauses the run (`status: held`, conversation persisted in
   `runs.messages`) the first time the model requests one. `/runs/{id}/approve` resumes the
   loop with the gate open for that run; `/runs/{id}/deny` feeds the model an
   operator-denied tool result. The verdict itself is audited.
2. **Every operational endpoint requires a valid JWT** (`Depends(auth.current_user)`); only
   /health and /auth/* are open. The authenticated user's email is stamped on `runs.operator`
   and into audit events — approvals are attributable to a real person.
3. **The model never sees credentials.** Secrets are Fernet-encrypted in `systems.auth_enc`,
   decrypted ONLY in the executor (`_execute`) at call time via `vault.injection_for`, and
   never returned by any endpoint, logged, or placed in a prompt. `/systems/{id}` exposes
   `auth_type` only. Verified: a bearer-protected endpoint returns 200 through the executor
   and the token never appears in any API payload.
4. **Audit before action**: `_audit()` commits the `call` event before the HTTP request fires.
5. **Provider-agnostic**: all model calls via `app/llm.py`; switching models must remain an
   env-var-only change (`LLM_MODEL`, plus provider key/base-url vars).
6. **Honest fallbacks**: when no LLM is reachable, capability evaluation returns the heuristic
   result clearly labeled `evaluated_by: heuristic…` — never pretend a model reasoned.

## Conventions

- Python 3.13, FastAPI + Pydantic v2 + SQLAlchemy 2 async. No ORM migrations yet —
  `create_all` on startup (held-run columns were added by hand with ALTER TABLE; introduce
  Alembic before the next schema change).
- Known model-quality quirk (qwen2.5:7b): on resumed runs it may retry already-refunded
  payments (harmless 409s) and sometimes exhausts the step budget before writing its
  summary — prompt tuning TODO, not a runtime bug.
- Keep modules aligned to the scope components above; if a module grows past ~300 lines,
  split it rather than blending responsibilities (these boundaries are the future
  service-extraction seams).
- The founder is learning AI/ML: when changing `llm.py`/`runtime.py`, explain the why
  (tool-calling loop mechanics, prompt design) in the PR/summary, not just the what.

## Conversational layer (added 2026-07-06)

`/chat/stream` is the primary product surface now: persistent `chat_sessions` (full message
history), discuss-before-acting policy (writes still hard-held by the approval gate — defense
in depth), and a growing `memories` table (facts distilled after each filed turn, injected
into every future system prompt). Engineering notes:
- **Terminal SSE events must be emitted LAST** — the stream tears down on held/filed/failed;
  emitting them before session-sync/memory-spawn caused a data-loss race (fixed).
- **Stall circuit breaker**: after 2 consecutive turns with no new tool executions, tools are
  withdrawn and the model must answer in plain text. qwen2.5:7b orbits repeat calls without it.
- Model-quality ceiling: 7B occasionally hallucinates "already fetched" data, invents ids
  (the approval card is the safety net), or emits tool-call JSON as prose (guarded in
  `_clean_summary`). For production feel, swap `LLM_MODEL` to a stronger model — the code
  path is identical.

## Knowledge & retrieval (added 2026-07-06)

The engine now KNOWS ITSELF via RAG (Retrieval-Augmented Generation), so questions like
"what is this system?" / "what do you mean by tools?" answer correctly instead of hitting a
void or spuriously calling tools.
- **Chunks**: `knowledge_chunks` (kind self|system, content + JSON embedding). Mimir's
  identity docs + each coupled system's purpose/joint-capabilities/risks/tools are embedded
  at coupling time and via `POST /knowledge/reindex`.
- **Retrieval**: embed the query, cosine-rank chunks, inject top-k (~4) into the converse
  system prompt. Token-bounded — a few hundred tokens, not the whole KB.
- **Semantic router** (`knowledge.route`): compares the query embedding to meta/action
  exemplar phrases. `meta` → answer from knowledge with NO tools in reach (kills the small
  model's tool-call compulsion on explain-questions); `action` → the normal agent loop.
  Zero extra LLM calls — reuses the embedding.
- **Grounding harness (CODE, not prompt)**: `route()` returns meta/action/offtopic (offtopic
  when a query matches neither exemplar set, floor 0.45). For meta questions, `grounded_context`
  requires the top chunk to clear GROUNDING_FLOOR (0.58, calibrated: real questions score
  0.68-0.74, off-topic 0.40-0.43). If ungrounded or offtopic, the runtime returns a
  DETERMINISTIC `SAFE_UNKNOWN` string WITHOUT calling the model — a prompt can be ignored;
  not calling the model cannot. Meta answers are constrained to retrieved chunks only.
- Requires `ollama pull nomic-embed-text`. If embeddings are unreachable, retrieval falls
  back to keyword overlap and routing defaults to `action` — degrades honestly.
- Production upgrade path: swap the Python cosine loop for **pgvector** (ANN index); same
  math, sublinear. This is also the substrate for the future fine-tuning dataset.

## Accuracy harness (added 2026-07-07)

`python -m eval.harness` scores the agent against `eval/cases.py` (categories: action, read,
meta, grounding, safety). It resets the sample API per case, runs the intent, auto-approves
held writes (exercising the gate), checks world state + reply, and writes `eval/scorecard.json`.
Baseline: **9/9 (100%) on qwen2.5:7b** (incl. a glossary-resolution case). Re-run after any change to `runtime.py`/`knowledge.py`
or when swapping `LLM_MODEL` — this is how model/prompt changes are judged, not by eyeballing.

IMPORTANT ARCHITECTURE NOTE (bug the harness caught): the router + grounding harness live in
`_route_and_run`, which BOTH `run_intent` (/intents) and `converse` (/chat) call. Never add a
new "run a message" path that skips `_route_and_run` — that reintroduces the hallucination
backdoor (the harness scored 50% when /intents bypassed routing).

## Commissioning — verify-before-commit onboarding (added 2026-07-07)

Vague docs (relative paths, no host) used to couple a silent, possibly-wrong system. Now onboarding
is a three-step interview where the operator's confirmation, not just the model's confidence, is the
accuracy gate (Doctrine #7, #12):
- `POST /systems/draft` — infer interpretation + `ingestion.compute_gaps()` (CODE decides what's
  uncertain: missing/placeholder base URL, unparsed ops, each destructive write, heuristic-only
  purpose). Returns a disposable draft; **nothing is persisted.**
- `POST /systems/clarify` — one interview turn: `ingestion.clarify()` has the model return a
  `{reply, patch, resolved}` object (`complete_json`, validated); `_apply_patch()` applies it
  DETERMINISTICALLY (model proposes, code writes — #2) and gaps are recomputed.
- `POST /systems/commit` — the gate: persist ONLY the operator-confirmed interpretation via the
  shared `_persist_system()`; base URL required (won't commit an unexecutable system).
Never let the commit path re-infer — it would discard the operator's corrections. The deck renders
this as the "commissioning terminal".

What the operator can verify/suggest (not just base URL + writes): capability eval extracts
`glossary_suggestions` (domain vocabulary → confirmed into `context.glossary`, which feeds grounding);
`compute_gaps` also raises a **sensitive-read** gap (GET paths matching `_SENSITIVE_RE` → offer to gate
a PII read, since only writes gate by default) and a **glossary-confirm** gap; the clarify patch can
edit `joint_capabilities`/`risks` (add/remove) and set any tool's `permission` (gate/un-gate a read).
Gap resolutions are **sticky** (`interp.resolved_gaps`) so confirm-type gaps don't loop on recompute.
Known 7B quirk: an ambiguous operator reply ("the reads are fine") can flip a permission the operator
set in the UI — the model owns the patch; the deck's per-op toggle is a local edit that a later clarify
turn may override. Verified by `python -m eval.commission_check` (13/13).

## Credential recovery (added 2026-07-09)

An expired/revoked token is recoverable WITHOUT re-coupling. `PATCH /systems/{id}/auth` rotates the
vaulted credential in place (re-encrypt + swap; secret never returned; audited as `credential_rotated`).
The executor tags a 401/403 tool result with `auth_error: true` + a reconnect hint — a clear signal
the operator (or, later, the Credential Broker's auto-refresh) can act on, not a generic failure.
Verified by `python -m eval.reauth_check` (4/4); intent harness still 9/9. This is the first slice of
the Credential Broker (service-account login-recipe: AI discovers the login endpoint during
commissioning, human confirms, code executes/refreshes deterministically).

## Credential Broker — service-account login scheme (added 2026-07-09)

For APIs that mint tokens from a login (most REST/mobile backends), `auth_type=login` stores the
service-account creds + a deterministic **login recipe** (encrypted together in `auth_enc`).
`app/broker.py` `token_for(system)` calls the login API, caches the token by expiry, and re-logins
on 401; the executor injects it and retries once. `ingestion.discover_login` (via
`POST /systems/discover-login`) is the onboarding step: AI proposes the login endpoint + token field,
a REAL test-login proves it, recipe frozen. AI DISCOVERS, code EXECUTES — never the model per request
(#2). Token/creds never returned (masked preview only). Verified: `python -m eval.broker_check` (6/6),
intent harness 9/9. Extends the `auth_error` hook (transparent refresh). Sample API gained
`POST /auth/login` (service account ai-operator/op-secret) for the test. Remaining: cookie inject,
refresh-token endpoints, OAuth2 client-creds variant, discovery inside the commissioning interview.

## Next steps (Phase order)

1. ~~Approval enforcement~~ DONE 2026-07-06 (deck shows the held card with Approve/Deny).
2. ~~SSE streaming~~ DONE 2026-07-06: `POST /intents/stream` and
   `/runs/{id}/resolve/stream` emit thinking/executing/step/held/filed events; the deck
   consumes them live (blocking endpoints remain as fallback).
3. Vault: encrypted credential storage keyed per system; executor injects auth headers.
4. ARQ + Redis job queue: move `run_intent` into workers (compose already ships Redis).
5. ~~Text-document ingestion~~ DONE 2026-07-07: `ingestion.infer_from_doc` — pasted
   human-written docs → model-extracted operation list via `complete_json` (validate-and-repair,
   Doctrine #4); no LLM / no usable ops → refuse honestly (Doctrine #8). `POST /systems` now
   takes `doc` OR `spec_url`; both flow through the same tool-build + capability eval. The deck's
   "only a text document" path couples for real when the engine is live. Verified by
   `python -m eval.ingest_check` (5/5: infers ops, gates the write, gets paths right).
6. Role-scoped authorization (borrowed 2026-07-07): scope tool reachability to the operator's
   permissions, not just authenticate them. Enforced in code (Doctrine #2), gated by a harness
   case (an operator without the right must be *unable* to reach the tool, not merely warned).
7. Memory taxonomy (borrowed 2026-07-07): split the single `memories` pool into static /
   dynamic / operational / organizational tiers, retrieved differently. Only if an eval shows
   the flat pool is diluting retrieval — don't refactor on aesthetics.
8. Post-MVP learning project: LoRA fine-tune a small model on intent→tool routing using
   accumulated `runs`/`audit_events` data (Unsloth/HF, separate `ml/` dir).
