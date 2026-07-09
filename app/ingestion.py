"""Ingestion (7.1) + tool generation (7.2) + capability evaluation (7.7).

Two front doors to the same pipeline:
  - `ingest_spec(url)`  — a documented API: fetch its OpenAPI spec, parse every
    operation into an executable tool.
  - `infer_from_doc(text)` — an UNDOCUMENTED API: the operator pastes human-written
    docs and the model extracts the operation list. Structured generation with a
    validate-and-repair contract (Doctrine #4), never trusted free text; if the model
    invents nothing usable we refuse honestly rather than fabricate endpoints.

Both yield `(spec, tools)`, then the same `evaluate_capabilities` reasons about what
each endpoint does alone and jointly. If no model is reachable, evaluation falls back
to spec-derived heuristics and says so.
"""

import json
import re

import httpx

from . import llm


def _tool_name(method: str, path: str, op: dict) -> str:
    if op.get("operationId"):
        name = re.sub(r"[^a-zA-Z0-9_]", "_", op["operationId"])
        return name[:60].lower()
    verb = {"get": "get", "post": "create", "put": "update", "patch": "update", "delete": "delete"}[method]
    noun = re.sub(r"[^a-zA-Z0-9]+", "_", path).strip("_") or "root"
    return f"{verb}_{noun}"[:60].lower()


def _parameters_schema(op: dict, spec: dict) -> dict:
    """Collapse path/query params + request body into one JSON Schema object."""
    props: dict = {}
    required: list[str] = []
    for p in op.get("parameters", []):
        props[p["name"]] = {
            "type": p.get("schema", {}).get("type", "string"),
            "description": p.get("description", ""),
        }
        if p.get("required"):
            required.append(p["name"])
    body = (
        op.get("requestBody", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
    )
    if body:
        if "$ref" in body:
            ref = body["$ref"].split("/")[-1]
            body = spec.get("components", {}).get("schemas", {}).get(ref, {})
        for k, v in body.get("properties", {}).items():
            props[k] = {"type": v.get("type", "string"), "description": v.get("description", "")}
        required += body.get("required", [])
    return {"type": "object", "properties": props, "required": sorted(set(required))}


WRITE_METHODS = {"post", "put", "patch", "delete"}


def _tools_from_spec(spec: dict) -> list[dict]:
    """Parse an OpenAPI `paths` object into tool definitions."""
    tools: list[dict] = []
    for path, ops in spec.get("paths", {}).items():
        for method, op in ops.items():
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            tools.append(
                {
                    "name": _tool_name(method, path, op),
                    "method": method.upper(),
                    "path": path,
                    "description": op.get("summary") or op.get("description") or "",
                    "parameters": _parameters_schema(op, spec),
                    # writes are gated by default — the security model's default stance
                    "permission": "approval" if method in WRITE_METHODS else "auto",
                }
            )
    return tools


async def ingest_spec(spec_url: str) -> tuple[dict, list[dict]]:
    """Fetch and parse a spec into tool definitions. Returns (spec, tools)."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(spec_url)
        resp.raise_for_status()
        spec = resp.json()
    return spec, _tools_from_spec(spec)


INFER_PROMPT = """You are converting human-written API documentation into a machine-readable
operation list so an AI execution layer can call this API safely.

Extract EVERY HTTP operation the documentation actually describes — no more, no less.
Do not invent endpoints, parameters, or paths that are not in the text.

Documentation:
\"\"\"
{doc}
\"\"\"

Respond with JSON only, exactly this shape:
{{
  "title": "short name for this API",
  "operations": [
    {{
      "method": "GET",
      "path": "/orders/{{id}}",
      "summary": "one sentence — what this operation does",
      "parameters": [
        {{"name": "id", "in": "path", "type": "string", "required": true, "description": "which order"}}
      ]
    }}
  ]
}}

Rules: method must be one of GET, POST, PUT, PATCH, DELETE. path must start with '/'.
'in' is one of path, query, body. Only list parameters the docs mention."""

_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}


def _tool_from_operation(op: dict) -> dict | None:
    """Turn one inferred operation dict into a tool def, or None if malformed."""
    method = str(op.get("method", "")).upper()
    path = str(op.get("path", ""))
    if method not in _METHODS or not path.startswith("/"):
        return None
    props: dict = {}
    required: list[str] = []
    for p in op.get("parameters", []) or []:
        name = p.get("name")
        if not name:
            continue
        props[name] = {"type": p.get("type", "string"), "description": p.get("description", "")}
        if p.get("required"):
            required.append(name)
    return {
        "name": _tool_name(method.lower(), path, {}),  # no operationId → verb_noun
        "method": method,
        "path": path,
        "description": op.get("summary", "") or "",
        "parameters": {"type": "object", "properties": props, "required": sorted(set(required))},
        "permission": "approval" if method.lower() in WRITE_METHODS else "auto",
    }


async def infer_from_doc(doc: str) -> tuple[dict, list[dict]]:
    """Infer tool defs from free-text API docs. Returns (spec-like dict, tools).

    Structured generation with a validate-and-repair contract — the model must
    return a well-formed operation list or we discard it. No LLM / no usable
    operations → empty tools, so the caller can refuse honestly (Doctrine #8)."""
    if not (doc or "").strip() or not await llm.available():
        return {"info": {"title": "Undocumented system"}}, []

    def _valid(obj):
        if not isinstance(obj, dict):
            return False, "top-level value must be a JSON object"
        ops = obj.get("operations")
        if not isinstance(ops, list) or not ops:
            return False, "'operations' must be a non-empty array"
        for i, op in enumerate(ops):
            if not isinstance(op, dict):
                return False, f"operations[{i}] must be an object"
            if str(op.get("method", "")).upper() not in _METHODS:
                return False, f"operations[{i}].method must be one of {sorted(_METHODS)}"
            if not str(op.get("path", "")).startswith("/"):
                return False, f"operations[{i}].path must start with '/'"
        return True, ""

    data = await llm.complete_json(
        [{"role": "user", "content": INFER_PROMPT.format(doc=doc[:6000])}],
        validate=_valid,
        temperature=0.1,
        max_tokens=1500,
    )
    if data is None:  # never trust unvalidated output
        return {"info": {"title": "Undocumented system"}}, []

    raw_ops = data["operations"]
    tools = [t for op in raw_ops if (t := _tool_from_operation(op))]
    # ops the model surfaced but we couldn't parse into a callable tool — surfaced
    # as a gap so the operator knows something was seen but dropped (no silent loss).
    dropped = len(raw_ops) - len(tools)
    spec = {"info": {"title": data.get("title") or "Undocumented system"}, "_dropped": dropped}
    return spec, tools


# ── Commissioning: verify-before-commit onboarding (Doctrine #7, #12) ────────────
# A draft interpretation is inferred, its low-confidence points are turned into
# targeted questions, and NOTHING is persisted until the operator confirms. Code
# decides what is uncertain; the model only phrases the questions and proposes
# structured patches — the operator's confirmation is the accuracy gate.

_PLACEHOLDER_RE = re.compile(r"\{\s*base[_ ]?url\s*\}|<\s*host\s*>|example\.com|localhost", re.I)
# reads whose path hints at personal/sensitive data — the operator may want them gated too
_SENSITIVE_RE = re.compile(r"user|customer|account|person|employee|ssn|email|phone|address|payment|card|salary", re.I)


def compute_gaps(base_url: str | None, tools: list[dict], capabilities: dict, spec: dict) -> list[dict]:
    """Code-identified low-confidence items → targeted questions. This is the
    grounding: the model doesn't decide what it's unsure about, the code does."""
    gaps: list[dict] = []
    bu = (base_url or "").strip()
    if not bu or _PLACEHOLDER_RE.search(bu):
        gaps.append({
            "id": "base_url",
            "kind": "base_url_missing",
            "question": "I don't have a real host to execute against — the docs only give relative "
                        "paths. What is the base URL (e.g. https://api.vendor.com)? I won't guess one.",
        })
    dropped = spec.get("_dropped", 0)
    if dropped:
        gaps.append({
            "id": "dropped_ops",
            "kind": "unparsed_ops",
            "question": f"I saw about {dropped} operation(s) in your notes I couldn't parse into a "
                        "clean endpoint. Can you restate them as 'METHOD /path — what it does'?",
        })
    for t in tools:
        if t["method"] != "GET":
            gaps.append({
                "id": f"write:{t['name']}",
                "kind": "destructive_write",
                "tool": t["name"],
                "question": f"I read '{t['name']}' ({t['method']} {t['path']}) as a change to your data, "
                            "so I'll hold it for approval every time. Is that correct — and what exactly does it do?",
            })
    # reads that look like they expose personal data — only writes are gated by
    # default, so ask whether these should be held for approval too.
    sensitive = [t["name"] for t in tools
                 if t["method"] == "GET" and t["permission"] != "approval" and _SENSITIVE_RE.search(t["path"])]
    if sensitive:
        gaps.append({
            "id": "sensitive_reads",
            "kind": "sensitive_read",
            "tools": sensitive,
            "question": f"These reads may return personal or sensitive data: {', '.join(sensitive)}. "
                        "They're auto-run right now. Do any of them need to be held for approval too?",
        })
    # domain vocabulary I extracted — confirm it so the agent speaks your language.
    gs = capabilities.get("glossary_suggestions") or {}
    if gs:
        terms = "; ".join(f"'{k}' = {v}" for k, v in gs.items())
        gaps.append({
            "id": "glossary",
            "kind": "glossary",
            "question": f"I picked up this vocabulary from your docs — is it right, and am I missing any "
                        f"terms your team uses? {terms}",
        })
    if str(capabilities.get("evaluated_by", "")).startswith("heuristic"):
        gaps.append({
            "id": "purpose",
            "kind": "weak_purpose",
            "question": "I couldn't reach the model to analyse this system, so my summary is only "
                        "spec-derived. In one line, what is this system for?",
        })
    return gaps


def _summarize(interp: dict) -> str:
    """Compact text view of the interpretation for the model to reason over."""
    caps = interp.get("capabilities", {})
    lines = [f"System purpose: {caps.get('system_purpose', '(unknown)')}",
             f"Base URL: {interp.get('base_url') or '(not provided)'}", "Operations:"]
    for t in interp.get("tools", []):
        gate = "GATED" if t["permission"] == "approval" else "auto"
        lines.append(f"  - {t['name']} [{t['method']} {t['path']}] ({gate}): "
                     f"{caps.get('tools', {}).get(t['name'], t.get('description', ''))}")
    if caps.get("joint_capabilities"):
        lines.append("Joint capabilities: " + "; ".join(caps["joint_capabilities"]))
    if caps.get("risks"):
        lines.append("Risks: " + "; ".join(caps["risks"]))
    gloss = {**(caps.get("glossary_suggestions") or {}), **((interp.get("context") or {}).get("glossary") or {})}
    if gloss:
        lines.append("Glossary: " + "; ".join(f"'{k}'={v}" for k, v in gloss.items()))
    return "\n".join(lines)


CLARIFY_PROMPT = """You are commissioning a newly-connected system with its operator. You inferred
this interpretation from their API docs; now you are confirming it is correct before anything is
saved. Be precise and grounded — never invent endpoints or facts the operator didn't give you.

Current interpretation:
{summary}

Still unconfirmed:
{gaps}

The operator just said:
"{message}"

Reply with JSON only, exactly this shape:
{{
  "reply": "one or two sentences — acknowledge what they clarified, and ask the single most important remaining question (or confirm you're ready if nothing remains)",
  "patch": {{
    "base_url": "<set ONLY if they gave a host, else omit>",
    "system_purpose": "<set ONLY if they corrected the purpose, else omit>",
    "tools": {{"<tool_name>": {{"purpose": "<corrected purpose>", "permission": "auto|approval"}}}},
    "glossary": {{"<term>": "<meaning>"}},
    "joint_capabilities": {{"add": ["<new workflow the operator described>"], "remove": ["<exact existing text to drop>"]}},
    "risks": {{"add": ["<risk the operator raised>"], "remove": ["<exact existing text to drop>"]}},
    "resolved": ["<gap id the operator just answered>", ...]
  }}
}}
Only include patch keys the operator actually addressed. Omit everything else. To gate a read for
approval, set that tool's permission to "approval". 'remove' text must match an existing item exactly."""


def _apply_patch(interp: dict, patch: dict) -> dict:
    """Apply the model's proposed patch deterministically (code enforces — #2)."""
    caps = interp.setdefault("capabilities", {})
    if isinstance(patch.get("base_url"), str) and patch["base_url"].strip():
        interp["base_url"] = patch["base_url"].strip()
    if isinstance(patch.get("system_purpose"), str) and patch["system_purpose"].strip():
        caps["system_purpose"] = patch["system_purpose"].strip()
    tool_names = {t["name"] for t in interp.get("tools", [])}
    for name, upd in (patch.get("tools") or {}).items():
        if name not in tool_names or not isinstance(upd, dict):
            continue
        if isinstance(upd.get("purpose"), str) and upd["purpose"].strip():
            caps.setdefault("tools", {})[name] = upd["purpose"].strip()
        if upd.get("permission") in ("auto", "approval"):
            for t in interp["tools"]:
                if t["name"] == name:
                    t["permission"] = upd["permission"]
    gloss = patch.get("glossary")
    if isinstance(gloss, dict) and gloss:
        ctx = interp.setdefault("context", {})
        ctx.setdefault("glossary", {}).update({str(k): str(v) for k, v in gloss.items()})
    for field in ("joint_capabilities", "risks"):
        upd = patch.get(field)
        if not isinstance(upd, dict):
            continue
        current = list(caps.get(field) or [])
        for item in upd.get("remove") or []:
            if item in current:
                current.remove(item)
        for item in upd.get("add") or []:
            if isinstance(item, str) and item.strip() and item not in current:
                current.append(item.strip())
        caps[field] = current
    return interp


async def clarify(interp: dict, message: str, history: list[dict]) -> dict:
    """One commissioning turn: model proposes a reply + structured patch, code
    applies it, gaps are recomputed. Returns {reply, interpretation, gaps}."""
    gaps = interp.get("gaps", [])
    gap_text = "\n".join(f"  - [{g['id']}] {g['question']}" for g in gaps) or "  (nothing — ready to commit)"
    prompt = CLARIFY_PROMPT.format(summary=_summarize(interp), gaps=gap_text, message=message[:1000])

    def _valid(obj):
        if not isinstance(obj, dict):
            return False, "top-level must be a JSON object"
        if not isinstance(obj.get("reply"), str):
            return False, "missing string field 'reply'"
        if not isinstance(obj.get("patch", {}), dict):
            return False, "'patch' must be an object"
        return True, ""

    data = await llm.complete_json(
        [{"role": "system", "content": "You confirm inferred API interpretations with operators."}]
        + history[-6:]
        + [{"role": "user", "content": prompt}],
        validate=_valid,
        temperature=0.2,
        max_tokens=700,
    )
    if data is None:  # honest degrade — no unvalidated output applied
        return {"reply": "I didn't catch that cleanly — can you restate it?", "interpretation": interp, "gaps": gaps}

    patch = data.get("patch") or {}
    interp = _apply_patch(interp, patch)
    # resolutions are STICKY — once the operator confirms a gap it stays closed, so
    # confirm-type gaps (glossary, sensitive reads, dropped ops, writes) don't reappear
    # on the next structural recompute and loop forever.
    all_resolved = set(interp.get("resolved_gaps") or []) | set(patch.get("resolved") or [])
    interp["resolved_gaps"] = sorted(all_resolved)
    fresh = compute_gaps(interp.get("base_url"), interp.get("tools", []), interp.get("capabilities", {}),
                         {"_dropped": 0})  # dropped_ops isn't structurally recomputable
    if any(g["id"] == "dropped_ops" for g in gaps):
        fresh += [g for g in gaps if g["id"] == "dropped_ops"]
    kept = [g for g in fresh if g["id"] not in all_resolved]
    interp["gaps"] = kept
    return {"reply": data["reply"], "interpretation": interp, "gaps": kept}


# ── Login-recipe discovery (Credential Broker onboarding) ────────────────────────
# The operator gives a dedicated service-account credential; the AI proposes HOW to
# exchange it for a token (which endpoint, what the response token field is called),
# we TEST it against the real API, and only a proven recipe is returned. AI discovers,
# a real login proves it, code executes it forever after (Doctrine #2, #7).

_LOGIN_REQ_PROMPT = """From this API's documentation, identify the LOGIN endpoint that exchanges a
username/password for an access token (often /auth/login, /login, /token, /sessions).

Documentation:
\"\"\"
{doc}
\"\"\"

Respond with JSON only:
{{"login_path": "/auth/login", "username_field": "username", "password_field": "password"}}
Use the exact field names the docs show for the credentials in the login request body. If the docs
don't describe a login endpoint, set login_path to "".
"""

_TOKEN_FIELD_PROMPT = """A login request returned this JSON response:
{response}

Identify which field holds the access token the client should send on future requests, and which (if
any) holds the token lifetime in seconds. Respond with JSON only:
{{"token_path": "access_token", "expiry_path": "expires_in"}}
Use dot-paths for nested fields (e.g. "data.token"). If there is no expiry field, set expiry_path to "".
"""


async def discover_login(base_url: str, doc: str, username: str, password: str,
                         login_path: str | None = None) -> dict:
    """Propose + PROVE a login recipe. Returns {ok, recipe?, reason, response_keys?}.
    The token is never returned — only a masked preview and the recipe shape."""
    if not await llm.available():
        return {"ok": False, "reason": "no model available to analyse the login flow"}

    # 1. AI proposes the login request shape from the docs (unless the operator gave a path)
    req = {"login_path": login_path or "", "username_field": "username", "password_field": "password"}
    if not login_path:
        proposed = await llm.complete_json(
            [{"role": "user", "content": _LOGIN_REQ_PROMPT.format(doc=(doc or "")[:5000])}],
            validate=lambda o: (isinstance(o, dict) and isinstance(o.get("login_path"), str),
                                "need a JSON object with a string login_path"),
            temperature=0.1, max_tokens=200,
        )
        if not proposed or not proposed.get("login_path", "").startswith("/"):
            return {"ok": False, "reason": "couldn't find a login endpoint in the docs — tell me the login path"}
        req.update({k: proposed.get(k) or req[k] for k in req})

    # 2. TEST the login for real (verify-before-commit)
    url = base_url.rstrip("/") + req["login_path"]
    body = {req["username_field"]: username, req["password_field"]: password}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(url, json=body)
    except httpx.HTTPError as exc:
        return {"ok": False, "reason": f"login request failed: {exc}", "login_path": req["login_path"]}
    if resp.status_code >= 400:
        return {"ok": False, "reason": f"login returned {resp.status_code} — check the credentials / path",
                "login_path": req["login_path"]}
    try:
        data = resp.json()
    except ValueError:
        return {"ok": False, "reason": "login response was not JSON", "login_path": req["login_path"]}

    # 3. AI locates the token field IN THE REAL RESPONSE (naming isn't standardized)
    field = await llm.complete_json(
        [{"role": "user", "content": _TOKEN_FIELD_PROMPT.format(response=json.dumps(data)[:1500])}],
        validate=lambda o: (isinstance(o, dict) and isinstance(o.get("token_path"), str) and bool(o["token_path"]),
                            "need a JSON object with a non-empty token_path"),
        temperature=0.1, max_tokens=120,
    )
    from . import broker  # local import avoids a cycle
    token = broker._dig(data, field["token_path"]) if field else None
    if not isinstance(token, str) or not token:
        return {"ok": False, "reason": "logged in, but couldn't locate the token field — tell me which field it is",
                "response_keys": list(data.keys()) if isinstance(data, dict) else []}

    recipe = {
        "login_path": req["login_path"], "method": "POST",
        "username_field": req["username_field"], "password_field": req["password_field"],
        "token_path": field["token_path"],
        "expiry_path": field.get("expiry_path") or "", "expiry_default_s": 3600,
    }
    return {"ok": True, "recipe": recipe, "token_preview": token[:4] + "…" + token[-2:],
            "response_keys": list(data.keys()) if isinstance(data, dict) else []}


EVAL_PROMPT = """You are evaluating an API that has just been connected to an AI execution layer.

{context}API title: {title}
Endpoints:
{endpoints}

Respond with JSON only, exactly this shape:
{{
  "system_purpose": "one sentence — what this system is for",
  "tools": {{"<tool_name>": "one sentence — what this specific operation does and when an agent should use it", ...}},
  "joint_capabilities": ["capability sentence combining 2+ endpoints", ...],
  "risks": ["one-sentence risk an operator should gate", ...],
  "glossary_suggestions": {{"<domain term an operator would say>": "<what it maps to in this system>"}}
}}
For glossary_suggestions: extract 2-6 business/domain terms an operator would naturally use that
map to something concrete in this API (a status, a field, an action). Empty object if none are
clearly implied. Do NOT invent terms the docs don't support."""


def context_block(context: dict | None) -> str:
    """Render business description + glossary for prompt injection. This is the
    grounding that turns 'get_user_details' from generic into domain-specific."""
    if not context:
        return ""
    parts = []
    if context.get("description"):
        parts.append(f"Business context: {context['description']}")
    gloss = context.get("glossary") or {}
    if gloss:
        terms = "; ".join(f"'{k}' means {v}" for k, v in gloss.items())
        parts.append(f"Business glossary: {terms}")
    return ("\n".join(parts) + "\n\n") if parts else ""


async def evaluate_capabilities(spec: dict, tools: list[dict], context: dict | None = None) -> dict:
    """The evaluation the deck shows: individual + joint capability analysis."""
    endpoints = "\n".join(
        f"- {t['name']} [{t['method']} {t['path']}]: {t['description'] or 'no summary'}"
        for t in tools
    )
    prompt = EVAL_PROMPT.format(
        context=context_block(context),
        title=spec.get("info", {}).get("title", "unknown"),
        endpoints=endpoints,
    )

    if await llm.available():
        def _valid(obj):
            if not isinstance(obj, dict):
                return False, "top-level value must be a JSON object"
            if not isinstance(obj.get("system_purpose"), str):
                return False, "missing string field 'system_purpose'"
            if not isinstance(obj.get("tools"), dict):
                return False, "'tools' must be an object mapping tool name -> description"
            return True, ""

        data = await llm.complete_json(
            [{"role": "user", "content": prompt}],
            validate=_valid,
            temperature=0.2,
            max_tokens=1200,
        )
        if data is not None:  # validated by contract, not just "parsed and hoped"
            data.setdefault("joint_capabilities", [])
            data.setdefault("risks", [])
            gs = data.get("glossary_suggestions")
            data["glossary_suggestions"] = (
                {str(k): str(v) for k, v in gs.items()} if isinstance(gs, dict) else {}
            )
            data["evaluated_by"] = "llm"
            return data
        # never trust unvalidated output — fall through to the honest heuristic

    # Heuristic fallback: honest about being spec-derived, not model-reasoned.
    reads = [t["name"] for t in tools if t["method"] == "GET"]
    writes = [t["name"] for t in tools if t["method"] != "GET"]
    return {
        "system_purpose": spec.get("info", {}).get("description")
        or spec.get("info", {}).get("title", "Connected system"),
        "tools": {t["name"]: (t["description"] or f"{t['method']} {t['path']}") for t in tools},
        "joint_capabilities": (
            [f"read state via {', '.join(reads[:4])} then act via {', '.join(writes[:4])}"]
            if reads and writes
            else []
        ),
        "risks": [f"{w} mutates data — held behind approval by default" for w in writes[:3]],
        "glossary_suggestions": {},
        "evaluated_by": "heuristic (no LLM reachable — install Ollama for full analysis)",
    }
