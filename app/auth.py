"""Authentication (7.4, operator identity).

Passwords are hashed with argon2 (memory-hard, the current standard) and the
hash never leaves this module. Sessions are stateless JWTs: a signed token the
client sends as `Authorization: Bearer <token>` on every request. The engine
verifies the signature — no server-side session store needed.
"""

import time

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import settings
from .db import SessionLocal, User

_ph = PasswordHasher()
_scheme = HTTPBearer(auto_error=False)


def hash_password(raw: str) -> str:
    return _ph.hash(raw)


def verify_password(raw: str, hashed: str) -> bool:
    try:
        return _ph.verify(hashed, raw)
    except VerifyMismatchError:
        return False


def issue_token(user: User) -> str:
    now = int(time.time())
    payload = {
        "sub": user.id,
        "email": user.email,
        "name": user.name,
        "iat": now,
        "exp": now + settings.jwt_expiry_hours * 3600,
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def _decode(token: str) -> dict:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise HTTPException(401, "invalid or expired session") from exc


async def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_scheme),
) -> User:
    """Dependency: rejects the request (401) unless a valid token is present.
    Attach this to every operational endpoint."""
    if creds is None:
        raise HTTPException(401, "authentication required")
    payload = _decode(creds.credentials)
    async with SessionLocal() as db:
        user = await db.get(User, payload["sub"])
    if user is None:
        raise HTTPException(401, "account no longer exists")
    return user


async def user_from_token(token: str | None) -> User | None:
    """Non-raising variant for SSE endpoints that read the token from a body/query."""
    if not token:
        return None
    try:
        payload = _decode(token)
    except HTTPException:
        return None
    async with SessionLocal() as db:
        return await db.get(User, payload["sub"])
