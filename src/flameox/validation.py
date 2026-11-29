"""Safe request-validation diagnostics shared by CLI and MCP transports."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from pydantic import ValidationError

from flameox.runtime_contracts import CAPTURE_PROVIDER_CONTRACTS


def validation_failure(error: ValidationError) -> dict[str, Any]:
    issue = error.errors(include_url=False, include_context=True)[0]
    context = issue.get("ctx") or {}
    expected = context.get("expected")
    accepted: list[str] | None = None
    if isinstance(expected, str):
        accepted = re.findall(r"'([^']*)'", expected) or [expected]
    message = (
        "Value must be one of the advertised tags."
        if issue["type"] == "union_tag_invalid"
        else str(issue["msg"])
    )
    marker = "accepted values: "
    if accepted is None and marker in message:
        accepted = [item.strip() for item in message.split(marker, 1)[1].split(",")]
    if _echoes_input(message, issue.get("input")):
        # Validator messages are not guaranteed caller-free; never reflect rejected input.
        message = "Value failed validation for this field."
    location = list(issue["loc"])
    # Pydantic inserts a selected union tag in loc. It is not an object key.
    if len(location) >= 2 and location[0] == "provider":
        if location[1] in CAPTURE_PROVIDER_CONTRACTS:
            location.pop(1)
    elif (
        len(location) >= 3
        and location[0] == "sources"
        and isinstance(location[1], int)
        and location[2] in {"path", "evidence"}
    ):
        location.pop(2)
    discriminator = context.get("discriminator")
    if issue["type"] in {"union_tag_not_found", "union_tag_invalid"} and isinstance(
        discriminator, str
    ):
        location.append(discriminator.strip("'"))
        expected_tags = context.get("expected_tags")
        if isinstance(expected_tags, str):
            accepted = [item.strip(" '") for item in expected_tags.split(",")]
    return {
        "code": "INVALID_INPUT",
        "message": message,
        "field_path": location,
        "accepted_values": accepted,
        "details": {"error_type": str(issue["type"])},
    }


_MIN_ECHO_LENGTH = 4
_MAX_INPUT_STRINGS = 4_096
_FIELD_NAME = re.compile(r"[a-z][a-z0-9_]*")


def _echoes_input(message: str, value: object) -> bool:
    return any(
        len(text) >= _MIN_ECHO_LENGTH
        and re.search(rf"(?<!\w){re.escape(text)}(?!\w)", message) is not None
        for text in _input_strings(value)
    )


def _input_strings(value: object) -> Iterator[str]:
    """Yield bounded caller strings from rejected input in traversal order."""
    pending = [value]
    seen = 0
    while pending and seen < _MAX_INPUT_STRINGS:
        item = pending.pop()
        seen += 1
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for key, child in item.items():
                pending.append(child)
                # Snake-case keys name schema fields that fixed messages may cite.
                if not (isinstance(key, str) and _FIELD_NAME.fullmatch(key)):
                    pending.append(key)
        elif isinstance(item, list | tuple):
            pending.extend(item)
