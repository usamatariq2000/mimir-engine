"""Credential Broker (7.4) — the "AI operator logs itself in" scheme.

For systems whose auth is a **login recipe** rather than a static token: the vault
stores a service-account credential (username/password) plus a deterministic recipe
that says how to exchange it for a token. The broker calls the login endpoint, caches
the token with its expiry, and re-logins when it lapses or a call comes back 401.

Doctrine: the recipe is DISCOVERED once (AI proposes, human confirms, real test-login)
and then EXECUTED by this code deterministically — the model is never in the per-request
path deciding what the token is (#2, code-enforces-not-prompts). The plaintext credential
lives only here and in the executor at call time — never returned, logged, or prompted.

Login recipe shape (stored encrypted alongside the creds in System.auth_enc):
    {
      "login_path":     "/auth/login",     # POST-ed against System.base_url
      "method":         "POST",
      "username_field": "username",         # how the creds are named in the login body
      "password_field": "password",
      "token_path":     "access_token",     # dot-path to the token in the JSON response
      "expiry_path":    "expires_in",       # optional dot-path to a lifetime in seconds
      "expiry_default_s": 3600              # used if expiry_path is absent/empty
    }
"""

import time

import httpx

from . import vault
from .config import settings

# in-memory token cache: system_id -> {"token": str, "exp": epoch_seconds}
# per-process is fine for the MVP (single worker); becomes Redis when we shard.
_CACHE: dict[str, dict] = {}
_SKEW_S = 30  # refresh a little before the real expiry to avoid edge-of-expiry 401s


def invalidate(system_id: str) -> None:
    """Drop the cached token — called when a call comes back 401/403 so the next
    request re-logins with the stored credential."""
    _CACHE.pop(system_id, None)


def _dig(obj, path: str):
    """Follow a dot-path (e.g. 'data.access_token') into a JSON value."""
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


async def _login(base_url: str, creds: dict, recipe: dict) -> tuple[str, int] | None:
    """Run the login recipe → (token, lifetime_seconds), or None on failure."""
    path = recipe.get("login_path")
    token_path = recipe.get("token_path", "access_token")
    if not path or not token_path:
        return None
    url = base_url.rstrip("/") + path
    body = {
        recipe.get("username_field", "username"): creds.get("username", ""),
        recipe.get("password_field", "password"): creds.get("password", ""),
    }
    try:
        async with httpx.AsyncClient(timeout=settings.tool_timeout_s) as client:
            resp = await client.request(recipe.get("method", "POST"), url, json=body)
        if resp.status_code >= 400:
            return None
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return None

    token = _dig(data, token_path)
    if not isinstance(token, str) or not token:
        return None
    ttl = recipe.get("expiry_path") and _dig(data, recipe["expiry_path"])
    try:
        ttl = int(ttl)
    except (TypeError, ValueError):
        ttl = int(recipe.get("expiry_default_s", 3600))
    return token, ttl


async def token_for(system) -> str | None:
    """Return a valid bearer token for a login-scheme system, minting/refreshing
    it as needed. None if login fails (the executor then calls unauthenticated,
    gets a 401, and surfaces auth_error — degrade honestly)."""
    cached = _CACHE.get(system.id)
    if cached and cached["exp"] - _SKEW_S > time.time():
        return cached["token"]

    blob = vault.decrypt_credential(system.auth_enc) if system.auth_enc else {}
    recipe = blob.get("recipe") or {}
    creds = {"username": blob.get("username"), "password": blob.get("password")}
    got = await _login(system.base_url, creds, recipe)
    if got is None:
        return None
    token, ttl = got
    _CACHE[system.id] = {"token": token, "exp": time.time() + max(ttl, 1)}
    return token
