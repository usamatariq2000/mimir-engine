"""Acme Commerce — the controlled sample system Mimir operates in development.

A deliberately small orders/payments/tickets API with a clean OpenAPI spec
(FastAPI generates it at /openapi.json). In-memory state, reseeded on boot.
"""

import random
import uuid
from datetime import date, timedelta

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="Acme Commerce API",
    description="Orders, payments and support tickets for the Acme demo store.",
    version="1.0.0",
)

# ── seed data (deterministic; /reset re-runs this so eval starts clean) ────
ORDERS: dict[str, dict] = {}
PAYMENTS: dict[str, dict] = {}
TICKETS: dict[str, dict] = {}


def seed() -> None:
    random.seed(7)
    ORDERS.clear()
    PAYMENTS.clear()
    TICKETS.clear()
    for i in range(30):
        oid = f"ord_{1000 + i}"
        pid = f"pay_{1000 + i}"
        failed = i % 5 == 0
        day = (date.today() - timedelta(days=random.randint(0, 3))).isoformat()
        ORDERS[oid] = {
            "id": oid,
            "customer": f"customer{i}@example.com",
            "total": round(random.uniform(20, 300), 2),
            "status": "paid" if not failed else "payment_failed",
            "date": day,
            "payment_id": pid,
        }
        PAYMENTS[pid] = {
            "id": pid,
            "order_id": oid,
            "amount": ORDERS[oid]["total"],
            "status": "failed" if failed else "succeeded",
            "date": day,
            "refunded": False,
        }
    for i in range(8):
        tid = f"tic_{100 + i}"
        TICKETS[tid] = {
            "id": tid,
            "customer": f"customer{i}@example.com",
            "subject": ["Where is my order?", "Refund please", "Wrong item"][i % 3],
            "status": "open" if i % 3 else "resolved",
            "replies": [],
        }


seed()


@app.post("/reset", include_in_schema=False)
def reset():
    seed()
    _ISSUED.clear()  # invalidate previously-minted tokens (exercises broker re-login)
    return {"reset": True, "failed_payments": sum(1 for p in PAYMENTS.values() if p["status"] == "failed")}


class Refund(BaseModel):
    payment_id: str
    reason: str = "requested"


class Reply(BaseModel):
    body: str


# A deliberately protected endpoint to prove the vault injects credentials.
# Accepts the static demo token OR any token minted by the login endpoint below —
# so the Credential Broker (creds → login → token) can be exercised end to end.
_ISSUED: set[str] = set()
_SERVICE_ACCOUNTS = {"ai-operator": "op-secret"}  # a customer's dedicated "AI operator" user


class LoginBody(BaseModel):
    username: str
    password: str


@app.post("/auth/login", summary="Log in with a service account, receive an access token")
def login(body: LoginBody):
    if _SERVICE_ACCOUNTS.get(body.username) != body.password:
        raise HTTPException(401, "invalid credentials")
    token = f"tok-{uuid.uuid4().hex[:16]}"
    _ISSUED.add(token)
    return {"access_token": token, "token_type": "bearer", "expires_in": 3600}


@app.get("/secure/status", summary="Protected status check — requires a bearer token")
def secure_status(authorization: str | None = Header(None)):
    prefix = "Bearer "
    token = authorization[len(prefix):] if authorization and authorization.startswith(prefix) else None
    if token != "acme-secret-token" and token not in _ISSUED:
        raise HTTPException(401, "missing or invalid bearer token")
    return {"secure": True, "message": "authenticated access granted", "tier": "premium"}


# ── orders ───────────────────────────────────────────────────────────────
@app.get("/orders", summary="List orders, optionally filtered by status or date")
def list_orders(status: str | None = None, date: str | None = None):
    rows = list(ORDERS.values())
    if status:
        rows = [o for o in rows if o["status"] == status]
    if date:
        rows = [o for o in rows if o["date"] == date]
    return rows


@app.get("/orders/{order_id}", summary="Get a single order")
def get_order(order_id: str):
    if order_id not in ORDERS:
        raise HTTPException(404, "no such order")
    return ORDERS[order_id]


# ── payments ─────────────────────────────────────────────────────────────
@app.get("/payments", summary="List payments, optionally filtered by status or date")
def list_payments(status: str | None = None, date: str | None = None):
    rows = list(PAYMENTS.values())
    if status:
        rows = [p for p in rows if p["status"] == status]
    if date:
        rows = [p for p in rows if p["date"] == date]
    return rows


@app.post("/refunds", status_code=201, summary="Refund a payment by id")
def create_refund(body: Refund):
    p = PAYMENTS.get(body.payment_id)
    if p is None:
        raise HTTPException(404, "no such payment")
    if p["refunded"]:
        raise HTTPException(409, "already refunded")
    p["refunded"] = True
    ORDERS[p["order_id"]]["status"] = "refunded"
    return {"refund_id": f"ref_{uuid.uuid4().hex[:8]}", "payment_id": p["id"], "amount": p["amount"]}


# ── tickets ──────────────────────────────────────────────────────────────
@app.get("/tickets", summary="List support tickets, optionally by status")
def list_tickets(status: str | None = None):
    rows = list(TICKETS.values())
    if status:
        rows = [t for t in rows if t["status"] == status]
    return rows


@app.post("/tickets/{ticket_id}/replies", status_code=201, summary="Reply to a ticket")
def reply_ticket(ticket_id: str, body: Reply):
    t = TICKETS.get(ticket_id)
    if t is None:
        raise HTTPException(404, "no such ticket")
    t["replies"].append(body.body)
    return {"ok": True, "replies": len(t["replies"])}
