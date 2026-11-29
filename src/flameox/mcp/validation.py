"""Normalize request-validation failures into actionable MCP results."""

from __future__ import annotations

from jsonschema import ValidationError as JsonSchemaValidationError
from pydantic import ValidationError

from flameox.mcp.result_contracts import AdjustRequestAction, ToolFailureEnvelope
from flameox.validation import validation_failure


def normalize_validation_error(
    error: ValidationError | JsonSchemaValidationError,
) -> ToolFailureEnvelope:
    value = validation_failure(error)
    value["code"] = "INVALID_REQUEST"
    value["next_action"] = AdjustRequestAction(
        kind="adjust_request",
        field_path=value["field_path"] or None,
        message=value["message"],
    )
    return ToolFailureEnvelope.model_validate(value)
