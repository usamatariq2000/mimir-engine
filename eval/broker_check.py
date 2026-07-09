"""Credential Broker check — the "AI operator logs itself in" scheme.

Proves the broker: store service-account creds + a login recipe → the engine mints
a token by calling the login API, uses it, and re-logins transparently when it lapses.

  1. couple a system with auth_type=login (creds + recipe) → creds never leak,
  2. an agent call succeeds — the broker logged in and injected a minted token,
  3. after the tokens are invalidated (sample /reset), the SAME call still works —
     the broker gets a 401, re-logins, and retries (transparent refresh),
  4. wrong creds → login fails → the call surfaces auth_error (honest degrade).

Run (engine, sample API, Ollama up):  python -m eval.broker_check
"""

import asyncio
import json as _json
import os

import httpx

ENGINE = os.environ.get("MIMIR_ENGINE", "http://127.0.0.1:8010")
SAMPLE = os.environ.get("MIMIR_SAMPLE", "http://127.0.0.1:8001")
TEST_USER = {"name": "Eval Bot", "email": "eval@mimir.local", "password": "evalsecret1"}
INTENT = "Call the protected tool get_secure_status and report exactly what it returns."

RECIPE = {"login_path": "/auth/login", "method": "POST", "token_path": "access_token",
          "expiry_path": "expires_in", "username_field": "username", "password_field": "password"}

_OK = ("premium", "authenticated", "granted", "secure")
_AUTH = ("auth", "401", "403", "credential", "expired", "invalid", "reconnect", "permission", "login")


def _has(text, words):
    t = (text or "").lower()
    return any(w in t for w in words)


async def _couple(client, H, name, password, recipe):
    r = await client.post(f"{ENGINE}/systems", headers=H, json={
        "name": name, "spec_url": f"{SAMPLE}/openapi.json", "base_url": SAMPLE,
        "auth": {"type": "login", "username": "ai-operator", "password": password, "recipe": recipe},
    })
    return r


async def _run(client, H):
    run = (await client.post(f"{ENGINE}/intents", json={"text": INTENT}, headers=H)).json()
    g = 0
    while run.get("status") == "held" and g < 3:
        g += 1
        run = (await client.post(f"{ENGINE}/runs/{run['id']}/approve", headers=H)).json()
    return run


async def main() -> int:
    checks: list[tuple[bool, str]] = []
    async with httpx.AsyncClient(timeout=180) as client:
        await client.post(f"{ENGINE}/auth/register", json=TEST_USER)
        tok = (await client.post(f"{ENGINE}/auth/login",
               json={"email": TEST_USER["email"], "password": TEST_USER["password"]})).json()["token"]
        H = {"authorization": f"Bearer {tok}"}

        # 0. AI discovers + PROVES the login recipe (real test-login), then we use it
        disc = (await client.post(f"{ENGINE}/systems/discover-login", headers=H, json={
            "base_url": SAMPLE, "login_path": "/auth/login",
            "username": "ai-operator", "password": "op-secret"})).json()
        checks.append((disc.get("ok") and disc.get("recipe", {}).get("token_path") == "access_token",
                       f"discovery proved a login recipe (token_path={disc.get('recipe', {}).get('token_path')})"))
        recipe = disc["recipe"] if disc.get("ok") else RECIPE

        # only one system exposes get_secure_status at a time (avoid tool-name ambiguity)
        good = await _couple(client, H, "Acme (login)", "op-secret", recipe)
        checks.append((good.status_code == 201, f"coupled login-scheme system ({good.status_code})"))
        sid = good.json().get("id") if good.status_code == 201 else None
        bsid = None

        try:
            # creds must not leak
            got = (await client.get(f"{ENGINE}/systems/{sid}", headers=H)).json()
            checks.append((got.get("auth_type") == "login" and "op-secret" not in _json.dumps(got),
                           "auth_type=login and service-account creds never leak"))

            # 2. broker logs in and the call succeeds
            r1 = await _run(client, H)
            checks.append((_has(r1.get("summary"), _OK),
                           f"broker minted a token, call succeeded: {(r1.get('summary') or '')[:70]}"))

            # 3. invalidate all minted tokens, then the SAME call must still work (re-login)
            await client.post(f"{SAMPLE}/reset")
            r2 = await _run(client, H)
            checks.append((_has(r2.get("summary"), _OK),
                           f"transparent re-login after token invalidation: {(r2.get('summary') or '')[:60]}"))

            # swap to a bad-creds system so its get_secure_status is the only one in reach
            await client.delete(f"{ENGINE}/systems/{sid}", headers=H)
            sid = None
            bad = await _couple(client, H, "Acme (bad login)", "WRONG-PASS", recipe)
            bsid = bad.json().get("id") if bad.status_code == 201 else None

            # 4. wrong creds → login fails → auth_error surfaced (honest degrade)
            r3 = await _run(client, H)
            checks.append((_has(r3.get("summary"), _AUTH),
                           f"wrong creds → auth failure surfaced: {(r3.get('summary') or '')[:60]}"))
        finally:
            for s in (sid, bsid):
                if s:
                    await client.delete(f"{ENGINE}/systems/{s}", headers=H)

        ok = all(p for p, _ in checks)
        print("=" * 64)
        print("  CREDENTIAL BROKER CHECK (service-account creds → login → token)")
        for passed, detail in checks:
            print(f"  [{'PASS' if passed else 'FAIL'}] {detail}")
        print("=" * 64)
        print(f"  {'ALL PASS' if ok else 'FAILED'}  ({sum(p for p, _ in checks)}/{len(checks)})")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
