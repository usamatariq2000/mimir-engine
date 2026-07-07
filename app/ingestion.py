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

    tools = [t for op in data["operations"] if (t := _tool_from_operation(op))]
    spec = {"info": {"title": data.get("title") or "Undocumented system"}}
    return spec, tools


EVAL_PROMPT = """You are evaluating an API that has just been connected to an AI execution layer.

{context}API title: {title}
Endpoints:
{endpoints}

Respond with JSON only, exactly this shape:
{{
  "system_purpose": "one sentence — what this system is for",
  "tools": {{"<tool_name>": "one sentence — what this specific operation does and when an agent should use it", ...}},
  "joint_capabilities": ["capability sentence combining 2+ endpoints", ...],
  "risks": ["one-sentence risk an operator should gate", ...]
}}"""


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
        "evaluated_by": "heuristic (no LLM reachable — install Ollama for full analysis)",
    }
