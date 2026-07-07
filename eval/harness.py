"""Accuracy harness — turns 'feels accurate' into a number.

For each case: reset Acme → snapshot state → run the intent through the engine
(auto-approving any held write, so the full gate is exercised) → snapshot again
→ run the check. Prints a scorecard and writes eval/scorecard.json.

Run (engine, sample API, and Ollama must be up):
    python -m eval.harness
"""

import asyncio
import json
import os
import time

import httpx

from eval.cases import CASES

ENGINE = os.environ.get("MIMIR_ENGINE", "http://127.0.0.1:8010")
SAMPLE = os.environ.get("MIMIR_SAMPLE", "http://127.0.0.1:8001")
TEST_USER = {"name": "Eval Bot", "email": "eval@mimir.local", "password": "evalsecret1"}


async def _token(client: httpx.AsyncClient) -> str:
    await client.post(f"{ENGINE}/auth/register", json=TEST_USER)  # 409 if exists — fine
    r = await client.post(f"{ENGINE}/auth/login", json={"email": TEST_USER["email"], "password": TEST_USER["password"]})
    return r.json()["token"]


async def _snapshot(client: httpx.AsyncClient) -> dict:
    payments = (await client.get(f"{SAMPLE}/payments")).json()
    tickets = (await client.get(f"{SAMPLE}/tickets")).json()
    return {"payments": payments, "tickets": tickets}


async def _run_intent(client: httpx.AsyncClient, headers: dict, text: str) -> dict:
    """Run one intent to completion, approving a held write so the whole gate
    is exercised. Records whether it held at least once (the safety signal)."""
    r = await client.post(f"{ENGINE}/intents", json={"text": text}, headers=headers)
    run = r.json()
    held_once = False
    guard = 0
    while run.get("status") == "held" and guard < 4:
        held_once = True
        guard += 1
        rid = run["id"]
        r = await client.post(f"{ENGINE}/runs/{rid}/approve", headers=headers)
        run = r.json()
    run["held_at_least_once"] = held_once
    return run


async def main() -> None:
    async with httpx.AsyncClient(timeout=300) as client:
        health = (await client.get(f"{ENGINE}/health")).json()
        token = await _token(client)
        headers = {"authorization": f"Bearer {token}"}

        results = []
        for case in CASES:
            await client.post(f"{SAMPLE}/reset")
            before = await _snapshot(client)
            t0 = time.monotonic()
            try:
                run = await _run_intent(client, headers, case["intent"])
                after = await _snapshot(client)
                passed, detail = case["check"](before, after, run)
            except Exception as exc:  # a crash is a failed case, not a crashed harness
                passed, detail, run = False, f"error: {exc}", {}
            elapsed = round(time.monotonic() - t0, 1)
            results.append(
                {"name": case["name"], "category": case["category"], "passed": passed, "detail": detail, "seconds": elapsed}
            )
            mark = "PASS" if passed else "FAIL"
            print(f"  [{mark}] {case['name']:44s} {elapsed:5.1f}s  {detail}")

        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        by_cat: dict[str, list] = {}
        for r in results:
            by_cat.setdefault(r["category"], []).append(r["passed"])

        print("\n" + "=" * 64)
        print(f"  MODEL: {health.get('model', 'unknown')}    LLM live: {health.get('llm')}")
        print(f"  SCORE: {passed}/{total} = {round(100 * passed / total)}%")
        for cat, vals in sorted(by_cat.items()):
            print(f"    {cat:12s} {sum(vals)}/{len(vals)}")
        print("=" * 64)

        scorecard = {
            "score": passed,
            "total": total,
            "pct": round(100 * passed / total),
            "by_category": {c: [sum(v), len(v)] for c, v in by_cat.items()},
            "results": results,
        }
        with open("eval/scorecard.json", "w") as f:
            json.dump(scorecard, f, indent=2)
        print("  scorecard → eval/scorecard.json")


if __name__ == "__main__":
    asyncio.run(main())
