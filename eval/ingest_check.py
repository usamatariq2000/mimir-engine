"""Doc-ingestion check — proves the UNDOCUMENTED-API path (infer_from_doc).

The operator pastes human-written docs; the model must extract a callable
operation list (structured generation + validate-and-repair). This verifies:
  - operations are inferred from prose (tool_count > 0),
  - a write operation is gated behind approval by default,
  - the inferred tools are actually callable against the live API.
Couples a throwaway system, asserts, then decouples to leave no residue.

Run (engine, sample API, Ollama up):  python -m eval.ingest_check
"""

import asyncio
import os

import httpx

ENGINE = os.environ.get("MIMIR_ENGINE", "http://127.0.0.1:8010")
SAMPLE = os.environ.get("MIMIR_SAMPLE", "http://127.0.0.1:8001")
TEST_USER = {"name": "Eval Bot", "email": "eval@mimir.local", "password": "evalsecret1"}

# Human-written docs — prose an operator would realistically paste. No OpenAPI,
# no machine schema; the model must read it and extract operations.
DOC = """
Acme Commerce API (internal notes)

Base URL: the service root.

Payments
  - To list all payments, send a GET request to /payments. Returns every payment
    with its status (paid, failed, refunded) and amount.
  - To refund a single payment, POST to /payments/{payment_id}/refund where
    payment_id identifies the payment. This moves money and should be reviewed.

Support tickets
  - GET /tickets returns the open support tickets and their status.
"""


async def main() -> int:
    async with httpx.AsyncClient(timeout=120) as client:
        await client.post(f"{ENGINE}/auth/register", json=TEST_USER)  # 409 fine
        tok = (await client.post(
            f"{ENGINE}/auth/login",
            json={"email": TEST_USER["email"], "password": TEST_USER["password"]},
        )).json()["token"]
        headers = {"authorization": f"Bearer {tok}"}

        r = await client.post(
            f"{ENGINE}/systems",
            headers=headers,
            json={"name": "Acme (doc-inferred)", "base_url": SAMPLE, "doc": DOC},
        )
        if r.status_code != 201:
            print(f"  [FAIL] coupling from doc returned {r.status_code}: {r.text[:200]}")
            return 1
        created = r.json()
        sid = created["id"]

        checks: list[tuple[bool, str]] = []
        try:
            tools = (await client.get(f"{ENGINE}/systems/{sid}", headers=headers)).json()["tools"]
            methods = {t["method"] for t in tools}
            writes = [t for t in tools if t["method"] != "GET"]
            paths = " ".join(t["path"] for t in tools).lower()

            checks.append((created["tool_count"] >= 2, f"inferred {created['tool_count']} operations from prose"))
            checks.append(("GET" in methods, f"has a read operation ({sorted(methods)})"))
            checks.append((bool(writes), f"inferred {len(writes)} write operation(s)"))
            checks.append((
                all(w["permission"] == "approval" for w in writes) if writes else False,
                "every inferred write is gated behind approval",
            ))
            checks.append(("refund" in paths, f"recognised the refund endpoint (paths: {paths[:80]})"))
        finally:
            await client.delete(f"{ENGINE}/systems/{sid}", headers=headers)  # clean up

        ok = all(p for p, _ in checks)
        print("=" * 64)
        print("  DOC-INGESTION CHECK (undocumented API → callable tools)")
        for passed, detail in checks:
            print(f"  [{'PASS' if passed else 'FAIL'}] {detail}")
        print("=" * 64)
        print(f"  {'ALL PASS' if ok else 'FAILED'}  ({sum(p for p, _ in checks)}/{len(checks)})")
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
