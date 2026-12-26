"""Signed tokens for server-side auth and human approvals (HMAC-SHA256, standard library only).

Two token types, each with its own key:

  session   Who the customer is. Issued by the host app after the customer signs in. The MCP server
            verifies it on every call and scopes every tool to that customer.
  approval  A human reviewer's sign-off on ONE write: the exact tool, the exact arguments, the customer,
            the idempotency key and a short expiry. Issued by the review service. The MCP server refuses
            destructive writes without a valid, unused one.

Neither token passes through the LLM. The host puts them in the MCP request's `_meta`, which is separate
from the tool arguments the model writes, so a prompt-injected model can't forge or replay them.

    python -m supportdesk.auth keys                  # print fresh keys as shell exports
    python -m supportdesk.auth session C1            # session token for customer C1 (uses the env keys)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field

SESSION_META = "supportdesk/session"
APPROVAL_META = "supportdesk/approval"
IDEMPOTENCY_META = "supportdesk/idempotency_key"

SESSION_TTL = 3600   # seconds
APPROVAL_TTL = 600   # a human approval is good for ten minutes
MIN_KEY_BYTES = 32
MAX_TOKEN_CHARS = 4096

SESSION_KEY_ENV = "SUPPORTDESK_SESSION_KEY"
APPROVAL_KEY_ENV = "SUPPORTDESK_APPROVAL_KEY"


class AuthError(Exception):
    """A token is missing, malformed, forged, expired, or doesn't cover the call it came with."""


@dataclass(frozen=True)
class Keys:
    session: bytes = field(repr=False)
    approval: bytes = field(repr=False)

    def __post_init__(self):
        if len(self.session) < MIN_KEY_BYTES or len(self.approval) < MIN_KEY_BYTES:
            raise AuthError(f"keys must be at least {MIN_KEY_BYTES} bytes")
        if hmac.compare_digest(self.session, self.approval):
            raise AuthError("the session and approval keys must be different")

    @classmethod
    def generate(cls) -> "Keys":
        return cls(secrets.token_bytes(32), secrets.token_bytes(32))

    @classmethod
    def from_env(cls, env=os.environ) -> "Keys":
        """Hex keys from the environment. Fails closed: no keys, no server."""
        try:
            return cls(bytes.fromhex(env[SESSION_KEY_ENV]), bytes.fromhex(env[APPROVAL_KEY_ENV]))
        except KeyError as e:
            raise AuthError(f"{e.args[0]} is not set; run `python -m supportdesk.auth keys`") from None
        except ValueError:
            raise AuthError(f"{SESSION_KEY_ENV} and {APPROVAL_KEY_ENV} must be hex") from None

    @classmethod
    def env_present(cls, env=os.environ) -> bool:
        return SESSION_KEY_ENV in env and APPROVAL_KEY_ENV in env


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _mac(key: bytes, body: str) -> str:
    return _b64(hmac.new(key, body.encode(), hashlib.sha256).digest())


def _sign(key: bytes, typ: str, claims: dict, ttl: int, now: float | None = None) -> str:
    now = time.time() if now is None else now
    payload = {**claims, "typ": typ, "iat": int(now), "exp": int(now + ttl), "jti": secrets.token_hex(16)}
    body = _b64(canonical(payload))
    return f"{body}.{_mac(key, body)}"


def _verify(key: bytes, token, typ: str, now: float | None = None) -> dict:
    if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_CHARS or token.count(".") != 1:
        raise AuthError("missing or malformed token")
    body, sig = token.split(".")
    if not hmac.compare_digest(sig.encode(), _mac(key, body).encode()):
        raise AuthError("bad signature")
    try:
        claims = json.loads(_unb64(body))
    except ValueError:
        raise AuthError("missing or malformed token") from None
    if not isinstance(claims, dict) or claims.get("typ") != typ:
        raise AuthError(f"not a {typ} token")
    now = time.time() if now is None else now
    if not isinstance(claims.get("exp"), int) or claims["exp"] <= now:
        raise AuthError("token expired")
    return claims


# ---------- sessions ----------

def issue_session(keys: Keys, customer_id: str, ttl: int = SESSION_TTL, now: float | None = None) -> str:
    return _sign(keys.session, "session", {"sub": customer_id}, ttl, now)


def verify_session(keys: Keys, token, now: float | None = None) -> str:
    """Returns the customer id the session belongs to."""
    sub = _verify(keys.session, token, "session", now).get("sub")
    if not isinstance(sub, str) or not sub:
        raise AuthError("session has no customer")
    return sub


# ---------- approvals ----------

def issue_approval(keys: Keys, *, tool: str, args: dict, customer_id: str, idempotency_key: str,
                   reviewer: str = "human", ttl: int = APPROVAL_TTL, now: float | None = None) -> str:
    claims = {"sub": customer_id, "tool": tool, "args": digest(args), "idem": idempotency_key, "reviewer": reviewer}
    return _sign(keys.approval, "approval", claims, ttl, now)


def verify_approval(keys: Keys, token, *, tool: str, args: dict, customer_id: str, idempotency_key: str,
                    now: float | None = None) -> dict:
    """Checks the approval is genuine, unexpired, and covers exactly this call. Single use is the caller's job."""
    claims = _verify(keys.approval, token, "approval", now)
    expected = {"tool": tool, "args": digest(args), "sub": customer_id, "idem": idempotency_key}
    wrong = [k for k, v in expected.items() if claims.get(k) != v]
    if wrong:
        names = {"tool": "tool", "args": "arguments", "sub": "customer", "idem": "idempotency key"}
        raise AuthError("approval does not cover this call (different " + ", ".join(names[k] for k in wrong) + ")")
    return claims


def main() -> None:
    ap = argparse.ArgumentParser(description="Support desk keys and tokens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keys", help="print new keys as shell exports")
    s = sub.add_parser("session", help="issue a session token for a customer id")
    s.add_argument("customer_id")
    s.add_argument("--ttl", type=int, default=SESSION_TTL)
    args = ap.parse_args()
    if args.cmd == "keys":
        print(f"export {SESSION_KEY_ENV}={secrets.token_hex(32)}")
        print(f"export {APPROVAL_KEY_ENV}={secrets.token_hex(32)}")
    else:
        print(issue_session(Keys.from_env(), args.customer_id, args.ttl))


if __name__ == "__main__":
    main()
