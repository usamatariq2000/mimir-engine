"""Credential vault (7.4).

Per-system credentials are encrypted at rest with Fernet (AES-128-CBC + HMAC,
authenticated symmetric encryption). The plaintext secret exists only inside
this module and the executor at call time — it is NEVER returned by any API,
written to a log, or placed in an LLM prompt. That invariant is the whole point.

The Fernet key derives from VAULT_KEY (or falls back to the JWT secret) so dev
works with no extra setup; production MUST set a strong VAULT_KEY.
"""

import base64
import hashlib
import json

from cryptography.fernet import Fernet, InvalidToken

from .config import settings


def _fernet() -> Fernet:
    raw = (settings.vault_key or settings.jwt_secret).encode()
    key = base64.urlsafe_b64encode(hashlib.sha256(raw).digest())
    return Fernet(key)


def encrypt_credential(cred: dict) -> str:
    """Encrypt a credential dict → opaque token stored in System.auth_enc."""
    return _fernet().encrypt(json.dumps(cred).encode()).decode()


def decrypt_credential(token: str) -> dict:
    try:
        return json.loads(_fernet().decrypt(token.encode()).decode())
    except (InvalidToken, ValueError):
        return {}


# Supported schemes for the MVP. OAuth2 client-credentials (the "agent logs
# itself in" case) is the next increment — it needs a token-fetch + cache.
SCHEMES = {"none", "bearer", "api_key", "basic"}


def injection_for(auth_type: str, cred: dict) -> tuple[dict, tuple | None]:
    """Translate a decrypted credential into (extra_headers, httpx_basic_auth).
    Called by the executor per request. Returns nothing sensitive to callers
    other than the executor itself."""
    if auth_type == "bearer" and cred.get("token"):
        return {"Authorization": f"Bearer {cred['token']}"}, None
    if auth_type == "api_key" and cred.get("header") and cred.get("value"):
        return {cred["header"]: cred["value"]}, None
    if auth_type == "basic" and cred.get("username") is not None:
        return {}, (cred.get("username", ""), cred.get("password", ""))
    return {}, None
