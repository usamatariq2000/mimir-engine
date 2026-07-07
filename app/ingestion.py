"""Ingestion (7.1) + tool generation (7.2) + capability evaluation (7.7).

Given an OpenAPI spec URL: parse every operation into an executable tool,
then have the model evaluate the system — what each endpoint does on its
own, and what the endpoints enable jointly. If no model is reachable the
evaluation falls back to spec-derived heuristics and says so.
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


async def ingest_spec(spec_url: str) -> tuple[dict, list[dict]]:
    """Fetch and parse a spec into tool definitions. Returns (spec, tools)."""
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(spec_url)
        resp.raise_for_status()
        spec = resp.json()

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
