"""Local HMAC approval for a trusted, single-host deployment boundary.

The signing command and business process must be run by separately authorized
OS users. HMAC does not protect against arbitrary code in the verifier process,
which necessarily reads the shared secret. No key is bundled with RADE.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, fields
from pathlib import Path

from .knowledge_governance_write import _json
from .knowledge_governance_write_models import ApprovalCredential, VerifiedApproval
from .knowledge_governance_adjudication_models import (
    AdjudicationApprovalCredential, VerifiedAdjudicationApproval,
)
from .knowledge_recovery_execution_models import (
    RecoveryApprovalCredential, VerifiedRecoveryApproval,
)


_TYPES = {
    "governance": (ApprovalCredential, VerifiedApproval),
    "adjudication": (AdjudicationApprovalCredential, VerifiedAdjudicationApproval),
    "recovery": (RecoveryApprovalCredential, VerifiedRecoveryApproval),
}


def _key(path: Path) -> bytes:
    data = Path(path).read_bytes()
    if len(data) < 32 or len(data) > 4096:
        raise ValueError("approval key must contain 32 to 4096 random bytes")
    return data


def _policy(path: Path) -> dict[str, tuple[str, ...]]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or not value
            or any(not isinstance(actor, str) or not actor
                   or not isinstance(scopes, list)
                   or any(not isinstance(scope, str) for scope in scopes)
                   for actor, scopes in value.items())):
        raise ValueError("invalid local approval policy")
    return {actor: tuple(scopes) for actor, scopes in value.items()}


def _kind(credential) -> str:
    for name, (signed, _) in _TYPES.items():
        if type(credential) is signed:
            return name
    raise ValueError("unsupported approval credential")


def _signature(key: bytes, kind: str, values: dict) -> str:
    return hmac.new(key, _json({"domain": "RADE-local-approval-v1",
                                "kind": kind, "claims": values}).encode("utf-8"),
                    hashlib.sha256).hexdigest()


def _required_permission(kind: str, scopes: tuple[str, ...]) -> str:
    if kind == "recovery":
        return "recovery:commit"
    choices = [scope.removeprefix("decision:") for scope in scopes
               if scope.startswith("decision:")]
    if len(choices) != 1 or not choices[0]:
        raise ValueError("exactly one decision scope required")
    return kind + ":" + choices[0]


class LocalApprovalIssuer:
    """Use only in a separate, operator-controlled signing entry point."""

    def __init__(self, key_file: Path, policy_file: Path, *, issuer: str):
        self._key = _key(key_file)
        self._policy = _policy(policy_file)
        if not issuer:
            raise ValueError("issuer required")
        self.issuer = issuer

    def sign_request(self, kind: str, claims: dict) -> object:
        if kind not in _TYPES or not isinstance(claims, dict):
            raise ValueError("unsupported local approval request")
        signed_type, verified_type = _TYPES[kind]
        allowed = {field.name for field in fields(verified_type)}
        if set(claims) != allowed - {"issuer", "approval_id", "issued_at",
                                     "expires_at", "nonce", "key_id"}:
            raise ValueError("local approval request fields differ")
        actor = claims.get("actor_id")
        scopes = claims.get("scopes")
        if (not isinstance(actor, str) or actor not in self._policy
                or not isinstance(scopes, (tuple, list))):
            raise ValueError("local approval actor or scopes invalid")
        scopes = tuple(scopes)
        permission = _required_permission(kind, scopes)
        if permission not in self._policy[actor]:
            raise ValueError("local approval policy denies this action")
        now = int(time.time())
        value = dict(claims, scopes=scopes, issuer=self.issuer,
                     approval_id="local_" + secrets.token_hex(16),
                     issued_at=now, expires_at=now + 300,
                     nonce=secrets.token_hex(16),
                     key_id=hashlib.sha256(self._key).hexdigest()[:16])
        if "target_memory_versions" in value:
            targets = value["target_memory_versions"]
            if not isinstance(targets, (tuple, list)):
                raise ValueError("versioned approval targets required")
            value["target_memory_versions"] = tuple(tuple(item) for item in targets)
        return signed_type(**value, signature=_signature(self._key, kind, value))


class LocalApprovalVerifier:
    """Verifier for a trusted local application assembly; default services stay closed."""

    def __init__(self, key_file: Path, policy_file: Path, *, issuer: str):
        self._key = _key(key_file)
        self._policy = _policy(policy_file)
        self.issuer = issuer

    def verify(self, credential):
        kind = _kind(credential)
        signed_type, verified_type = _TYPES[kind]
        value = asdict(credential)
        signature = value.pop("signature")
        if (credential.issuer != self.issuer
                or credential.key_id != hashlib.sha256(self._key).hexdigest()[:16]
                or not isinstance(signature, str)
                or not hmac.compare_digest(signature, _signature(self._key, kind, value))):
            raise ValueError("local approval signature invalid")
        if (value["actor_id"] not in self._policy
                or _required_permission(kind, value["scopes"])
                   not in self._policy[value["actor_id"]]):
            raise ValueError("local approval policy denies this action")
        return verified_type(**value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sign one reviewed RADE approval request")
    parser.add_argument("--kind", choices=tuple(_TYPES), required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--policy-file", type=Path, required=True)
    parser.add_argument("--issuer", required=True)
    parser.add_argument("--request-file", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request_file.read_text(encoding="utf-8"))
    credential = LocalApprovalIssuer(args.key_file, args.policy_file,
                                     issuer=args.issuer).sign_request(args.kind, request)
    with args.output_file.open("x", encoding="utf-8") as output:
        output.write(_json(asdict(credential)) + "\n")


if __name__ == "__main__":
    main()
