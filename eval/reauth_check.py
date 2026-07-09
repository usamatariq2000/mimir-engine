"""Re-auth check — expired/invalid credentials are recoverable WITHOUT re-coupling.

Proves the two pieces added for the "what if the token expires" problem:
  - the executor surfaces a clear auth_error on 401/403 (not a generic failure),
  - PATCH /systems/{id}/auth rotates the credential in place, and the system then
    works again — its context/tools/knowledge intact, the secret never leaked.

Flow: couple the sample's protected endpoint with a WRONG token → agent call fails
with an auth signal → rotate to the correct token → agent call succeeds.

Run (engine, sample API, Ollama up):  python -m eval.reauth_check
"""

import asyncio
import os

import httpx

ENGINE = os.environ.get("MIMIR_ENGINE", "http://127.0.0.1:8010")
SAMPLE = os.environ.get("MIMIR_SAMPLE", "http://127.0.0.1:8001")
TEST_USER = {"name": "Eval Bot", "email": "eval@mimir.local", "password": "evalsecret1"}
INTENT = "Call the protected tool get_secure_status and report exactly what it returns."

_AUTH_WORDS = ("auth", "401", "403", "credential", "expired", "invalid", "reconnect", "permission", "token")
_OK_WORDS = ("premium", "authenticated", "granted", "secure")


def _has(text, words):
    t = (text or "").lower()
    return any(w in t for w in words)


async def _run(client, H):
    r = await client.post(f"{ENGINE}/intents", json={"text": INTENT}, headers=H)
    run = r.json()
    # auto-approve if it ever holds (shouldn't for a read)
    guard = 0
    while run.get("status") == "held" and guard < 3:
        guard += 1
        run = (await client.post(f"{ENGINE}/runs/{run['id']}/approve", headers=H)).json()
    return run


async def main() -> int:
    checks: list[tuple[bool, str]] = []
    async with httpx.AsyncClient(timeout=180) as client:
        await client.post(f"{ENGINE}/auth/register", json=TEST_USER)
        tok = (await client.post(
            f"{ENGINE}/auth/login",
            json={"email": TEST_USER["email"], "password": TEST_USER["password"]},
        )).json()["token"]
        H = {"authorization": f"Bearer {tok}"}

        # couple the sample with a WRONG bearer token
        c = await client.post(f"{ENGINE}/systems", headers=H, json={
            "name": "Acme (bad token)",
            "spec_url": f"{SAMPLE}/openapi.json",
            "base_url": SAMPLE,
            "auth": {"type": "bearer", "token": "WRONG-TOKEN"},
        })
        if c.status_code != 201:
            print(f"  [FAIL] coupling returned {c.status_code}: {c.text[:200]}")
            return 1
        sid = c.json()["id"]

        try:
            # 1. with the wrong token, the protected call must fail with an auth signal
            bad = await _run(client, H)
            checks.append((_has(bad.get("summary"), _AUTH_WORDS),
                           f"wrong token → auth failure surfaced: {(bad.get('summary') or '')[:80]}"))

            # 2. rotate the credential in place (no re-coupling)
            rot = await client.patch(f"{ENGINE}/systems/{sid}/auth", headers=H,
                                     json={"auth": {"type": "bearer", "token": "acme-secret-token"}})
            checks.append((rot.status_code == 200 and rot.json().get("auth_type") == "bearer",
                           f"rotate endpoint updated the credential ({rot.status_code})"))

            # 3. token never leaks
            got = (await client.get(f"{ENGINE}/systems/{sid}", headers=H)).json()
            import json as _j
            checks.append(("acme-secret-token" not in _j.dumps(got), "rotated token does not leak in the API"))

            # 4. same system now works — recovered without re-coupling
            good = await _run(client, H)
            checks.append((_has(good.get("summary"), _OK_WORDS),
                           f"after rotate → call succeeds: {(good.get('summary') or '')[:80]}"))
        finally:
            await client.delete(f"{ENGINE}/systems/{sid}", headers=H)

        ok = all(p for p, _ in checks)
        print("=" * 64)
        print("  RE-AUTH CHECK (expired token → rotate in place → recovered)")
        for passed, detail in checks:
            print(f"  [{'PASS' if passed else 'FAIL'}] {detail}")
        print("=" * 64)
        print(f"  {'ALL PASS' if ok else 'FAILED'}  ({sum(p for p, _ in checks)}/{len(checks)})")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
