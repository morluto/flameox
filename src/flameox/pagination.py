"""Wire encoding for page tokens and request binding for analysis continuations."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from flameox.canonical import canonical_bytes, unique_json_object
from flameox.runtime_contracts import RuntimeFailure


def encode_page_token(fields: Mapping[str, Any]) -> str:
    return base64.urlsafe_b64encode(canonical_bytes(fields)).decode("ascii").rstrip("=")


def decode_page_token(token: str) -> dict[str, Any]:
    padded = token + "=" * (-len(token) % 4)
    raw = base64.b64decode(padded, altchars=b"-_", validate=True)
    value = json.loads(raw, object_pairs_hook=unique_json_object)
    if not isinstance(value, dict):
        raise ValueError("Page token must contain an object")
    return value


def page_offset(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Page offset must be a nonnegative integer")
    return value


def _analysis_digest(identity: Mapping[str, Any]) -> str:
    semantic = dict(identity)
    if "inputs" in semantic:
        semantic["inputs"] = [
            {key: value for key, value in item.items() if key not in {"path", "role"}}
            for item in semantic["inputs"]
        ]
    return hashlib.sha256(canonical_bytes(semantic)).hexdigest()


@dataclass(frozen=True, slots=True)
class AnalysisPosition:
    offset: int
    projection_digest: str | None = None

    def verify_projection(self, digest: str) -> None:
        if self.projection_digest is not None and self.projection_digest != digest:
            raise RuntimeFailure(
                "MISSING_OR_CHANGED_INPUT",
                "The provider returned a different projection for this continuation.",
                remediation=("Start a new analysis at the first page.",),
            )


def analysis_continuation(
    identity: Mapping[str, Any], offset: int, *, projection_digest: str | None = None
) -> str:
    payload: dict[str, str | int] = {"request": _analysis_digest(identity), "offset": offset}
    if projection_digest is not None:
        payload["projection_digest"] = projection_digest
    checksum = hashlib.sha256(canonical_bytes(payload)).hexdigest()
    return encode_page_token({"checksum": checksum, "payload": payload})


def analysis_position(
    token: str | None,
    identity: Mapping[str, Any],
    default: int,
    *,
    bind_projection: bool,
) -> AnalysisPosition:
    if token is None:
        return AnalysisPosition(default)
    try:
        value = decode_page_token(token)
        payload = value["payload"]
        expected = hashlib.sha256(canonical_bytes(payload)).hexdigest()
        if payload["request"] != _analysis_digest(identity) or not secrets.compare_digest(
            value["checksum"], expected
        ):
            raise ValueError
        offset = page_offset(payload["offset"])
        if bind_projection:
            digest = payload.get("projection_digest")
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise RuntimeFailure(
                    "INVALID_INPUT",
                    "This continuation is missing a valid provider projection digest.",
                    remediation=("Start a new analysis at the first page.",),
                )
            return AnalysisPosition(offset, digest)
        return AnalysisPosition(offset)
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise RuntimeFailure(
            "INVALID_INPUT", "Continuation does not match this request and its inputs"
        ) from exc
