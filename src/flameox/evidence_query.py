"""Evidence inventory selection and the filter identity embedded in a continuation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from datetime import UTC, datetime

from flameox.canonical import canonical_bytes
from flameox.evidence_models import ManifestBody

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def creation_bounds_reversed(after: datetime | None, before: datetime | None) -> bool:
    # Datetimes sharing a zone compare wall times and ignore fold. Subtraction
    # from a UTC epoch gives exact instants even at the ends of the datetime range.
    return after is not None and before is not None and after - _EPOCH > before - _EPOCH


@dataclass(frozen=True, slots=True, kw_only=True)
class EvidenceQueryFilters:
    evidence_kind: str | None
    operation: str | None
    provider_id: str | None
    input_sha256: str | None
    created_after: datetime | None
    created_before: datetime | None

    def digest(self) -> str:
        filters = {}
        for field in fields(self):
            value = getattr(self, field.name)
            filters[field.name] = value.isoformat() if isinstance(value, datetime) else value
        return hashlib.sha256(canonical_bytes(filters)).hexdigest()

    def matches(self, body: ManifestBody) -> bool:
        if self.evidence_kind is not None and body.evidence_kind != self.evidence_kind:
            return False
        if self.operation is not None and body.operation != self.operation:
            return False
        if self.provider_id is not None:
            analysis_provider_matches = body.provider.id == self.provider_id
            capture_provider_matches = (
                body.capture_request is not None
                and body.capture_request.target.provider_id == self.provider_id
            )
            if not (analysis_provider_matches or capture_provider_matches):
                return False
        if self.input_sha256 is not None and all(
            item.sha256 != self.input_sha256 for item in body.inputs
        ):
            return False
        created_at = datetime.fromisoformat(body.episode.created_at)
        return not (
            (self.created_after is not None and created_at < self.created_after)
            or (self.created_before is not None and created_at > self.created_before)
        )
