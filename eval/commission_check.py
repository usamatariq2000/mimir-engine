"""Commissioning check — verify-before-commit onboarding for vague docs.

Simulates the operator pasting ambiguous notes (relative paths, no host — the
'{baseurl}/user/{id}' problem), then the AI interview: draft surfaces the gaps,
a clarify turn supplies the missing base URL, and only a confirmed draft commits.
Verifies:
  - draft is NOT persisted (system count unchanged after draft),
  - the missing base URL is raised as a gap (not guessed),
  - committing WITHOUT a base URL is refused,
  - a clarify turn resolves the base-URL gap,
  - commit then persists a real, callable system; cleans up after.

Run (engine, sample API, Ollama up):  python -m eval.commission_check
"""

import asyncio
import os

import httpx

ENGINE = os.environ.get("MIMIR_ENGINE", "http://127.0.0.1:8010")
SAMPLE = os.environ.get("MIMIR_SAMPLE", "http://127.0.0.1:8001")
TEST_USER = {"name": "Eval Bot", "email": "eval@mimir.local", "password": "evalsecret1"}

# Deliberately vague: relative paths, no host, a destructive write, and a read
# that exposes personal data ('/customers/{id}'). Exactly the ambiguity — and the
# domain vocabulary — the interview exists to resolve.
DOC = """
Our internal service.
- GET /payments lists payments and their status (a payment can be 'bounced').
- POST /payments/{payment_id}/refund refunds one payment.
- GET /tickets lists open support tickets.
- GET /customers/{id} returns a customer's profile and contact details.
"""


async def main() -> int:
    checks: list[tuple[bool, str]] = []
    async with httpx.AsyncClient(timeout=120) as client:
        await client.post(f"{ENGINE}/auth/register", json=TEST_USER)
        tok = (await client.post(
            f"{ENGINE}/auth/login",
            json={"email": TEST_USER["email"], "password": TEST_USER["password"]},
        )).json()["token"]
        H = {"authorization": f"Bearer {tok}"}

        async def n_systems() -> int:
            return len((await client.get(f"{ENGINE}/systems", headers=H)).json())

        before = await n_systems()

        # 1. DRAFT — async job: kick it off, then poll for the result
        d = await client.post(
            f"{ENGINE}/systems/draft", headers=H,
            json={"name": "Vague Svc", "doc": DOC},
        )
        if d.status_code != 202:
            print(f"  [FAIL] draft returned {d.status_code}: {d.text[:200]}")
            return 1
        job_id = d.json()["job_id"]
        draft = None
        for _ in range(120):  # up to ~2 min
            await asyncio.sleep(1)
            j = (await client.get(f"{ENGINE}/systems/draft/{job_id}", headers=H)).json()
            if j["status"] == "done":
                draft = j["result"]
                break
            if j["status"] == "error":
                print(f"  [FAIL] draft job errored: {j.get('detail')}")
                return 1
        if draft is None:
            print("  [FAIL] draft job did not finish in time")
            return 1
        gap_ids = {g["id"] for g in draft["gaps"]}

        checks.append((await n_systems() == before, "draft did NOT persist a system (still disposable)"))
        checks.append((len(draft["tools"]) >= 3, f"inferred {len(draft['tools'])} operations"))
        checks.append(("base_url" in gap_ids, f"raised the missing base URL as a gap (gaps: {sorted(gap_ids)})"))
        checks.append((
            any(g["id"].startswith("write:") for g in draft["gaps"]),
            "flagged the destructive write for confirmation",
        ))
        checks.append(("sensitive_reads" in gap_ids, "flagged the personal-data read (GET /customers) for gating"))
        checks.append((
            bool(draft["capabilities"].get("glossary_suggestions")),
            f"extracted domain vocabulary: {draft['capabilities'].get('glossary_suggestions')}",
        ))

        # 2. COMMIT without a base URL must be refused
        bad = await client.post(
            f"{ENGINE}/systems/commit", headers=H,
            json={"name": "Vague Svc", "interpretation": draft},
        )
        checks.append((bad.status_code == 422, f"commit without base URL refused ({bad.status_code})"))

        # 3a. CLARIFY — operator supplies host + gates the personal-data read
        c = await client.post(
            f"{ENGINE}/systems/clarify", headers=H,
            json={
                "interpretation": draft,
                "message": f"The base URL is {SAMPLE}. Also, gate the GET /customers read for approval — it exposes personal data.",
                "history": [],
            },
        )
        if c.status_code != 200:
            print(f"  [FAIL] clarify returned {c.status_code}: {c.text[:200]}")
            return 1
        refined = c.json()["interpretation"]
        refined_gaps = {g["id"] for g in c.json()["gaps"]}
        cust = next((t for t in refined["tools"] if "customer" in t["path"]), {})
        checks.append((
            refined.get("base_url", "").rstrip("/") == SAMPLE.rstrip("/"),
            f"clarify captured the base URL ({refined.get('base_url')!r})",
        ))
        checks.append(("base_url" not in refined_gaps, "base-URL gap cleared after clarification"))
        checks.append((cust.get("permission") == "approval", "operator's request gated the personal-data read"))

        # 3b. CLARIFY — operator adds a risk in their own words
        c2 = await client.post(
            f"{ENGINE}/systems/clarify", headers=H,
            json={
                "interpretation": refined,
                "message": "Add a risk: refunds over $500 need finance sign-off.",
                "history": [],
            },
        )
        refined = c2.json()["interpretation"] if c2.status_code == 200 else refined
        risks_text = " ".join(refined.get("capabilities", {}).get("risks", [])).lower()
        checks.append(("finance" in risks_text or "500" in risks_text, "operator's suggested risk was added to the reading"))

        # 4. COMMIT the confirmed interpretation → real, callable system
        ok = await client.post(
            f"{ENGINE}/systems/commit", headers=H,
            json={"name": "Vague Svc", "interpretation": refined},
        )
        committed = ok.status_code == 201
        checks.append((committed, f"commit persisted the confirmed system ({ok.status_code})"))
        if committed:
            sid = ok.json()["id"]
            checks.append((await n_systems() == before + 1, "system count increased by exactly one"))
            await client.delete(f"{ENGINE}/systems/{sid}", headers=H)  # clean up

        okall = all(p for p, _ in checks)
        print("=" * 64)
        print("  COMMISSIONING CHECK (vague docs → interview → confirmed commit)")
        for passed, detail in checks:
            print(f"  [{'PASS' if passed else 'FAIL'}] {detail}")
        print("=" * 64)
        print(f"  {'ALL PASS' if okall else 'FAILED'}  ({sum(p for p, _ in checks)}/{len(checks)})")
        return 0 if okall else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
