from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum, auto
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import unquote, urlsplit

from ijson import JSONError

from flameox.adapters.json_events import DuplicateJsonKeyError, JsonLocation, parse_json_events
from flameox.paths import resolve_allowing_missing

DEFAULT_EXCLUDE_PATHS = (
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "node_modules",
    "build",
    "dist",
    "target",
    "*.egg-info",
)

_RESULT_PREFIX: JsonLocation = ("runs", None, "results", None)
_LOCATION_PREFIX = (*_RESULT_PREFIX, "locations", None)
_MAX_IDENTIFIER_LENGTH = 1_024
_MAX_MESSAGE_LENGTH = 16_384
_MAX_ANALYZERS = 16
_MAX_ANALYZER_FIELD_LENGTH = 256


@dataclass(frozen=True, slots=True)
class SarifAnalyzer:
    name: str
    version: str | None


@dataclass(frozen=True, slots=True)
class SarifCandidate:
    run_index: int
    result_index: int
    rule_id: str | None
    level: str | None
    message: str
    relative_path: str
    start_line: int | None
    start_column: int | None
    end_line: int | None
    end_column: int | None
    provider_fingerprint: str | None
    provider_confidence: float | str | None


@dataclass(frozen=True, slots=True)
class SarifCoverage:
    result_count: int
    normalized_count: int
    excluded_count: int
    invalid_count: int
    omitted_count: int


@dataclass(frozen=True, slots=True)
class SarifParseResult:
    supported: bool
    complete: bool
    candidates: tuple[SarifCandidate, ...]
    analyzers: tuple[SarifAnalyzer, ...]
    exit_status: int | None
    coverage: SarifCoverage
    limitations: tuple[str, ...]


@dataclass(slots=True)
class _Results:
    candidates: list[SarifCandidate] = field(default_factory=list)
    excluded_count: int = 0
    omitted_count: int = 0
    invalid_reasons: Counter[str] = field(default_factory=Counter)


@dataclass(slots=True)
class _Run:
    current_result: _Result | None = None
    result_count: int = 0
    name: str | None = None
    version: str | None = None
    results: _Results = field(default_factory=_Results)
    analyzer_field_truncated: bool = False


@dataclass(slots=True)
class _Result:
    run_index: int
    result_index: int
    rule_id: str | None = None
    level: str | None = None
    message_text: str | None = None
    message_markdown: str | None = None
    uri: str | None = None
    uri_base_id: str | None = None
    start_line: int | None = None
    start_column: int | None = None
    end_line: int | None = None
    end_column: int | None = None
    guid: str | None = None
    fingerprint_name: str | None = None
    fingerprint_value: str | None = None
    confidence: float | str | None = None
    location_count: int = 0
    current_location_index: int | None = None
    field_errors: set[str] = field(default_factory=set)


class _SarifStructureError(ValueError):
    """Report structure failed a check with a fixed diagnostic."""


class _Excluded(Enum):
    BY_PATH = auto()


class _RootPhase(Enum):
    UNSEEN = auto()
    OPEN = auto()
    CLOSED = auto()


class _InvocationIssue(Enum):
    STRUCTURE = "SARIF invocations must be an array of objects."
    SUCCESS = "SARIF invocation executionSuccessful must be a boolean."
    EXIT_CODE = "SARIF invocation exitCode must be an integer."


@dataclass(slots=True)
class _Document:
    version: str | None = None
    root: _RootPhase = _RootPhase.UNSEEN
    runs_seen: bool = False
    current_run_index: int = -1
    current_run: _Run | None = None
    result_count: int = 0
    analyzers: list[SarifAnalyzer] = field(default_factory=list)
    analyzers_omitted_count: int = 0
    analyzer_truncation_count: int = 0
    exit_codes: set[int] = field(default_factory=set)
    unsuccessful_invocations: int = 0
    invocation_issues: set[_InvocationIssue] = field(default_factory=set)


class _PathPatterns:
    def __init__(self, patterns: tuple[str, ...]) -> None:
        literals = set()
        self.globs = []
        for pattern in patterns:
            if any(token in pattern for token in "*?["):
                self.globs.append(pattern)
            else:
                literals.add(PurePosixPath(pattern).as_posix())
        self.literals = literals
        self.prefixes = tuple(path + "/" for path in literals)

    def matches(self, path: str) -> bool:
        if "." in self.literals or path in self.literals or path.startswith(self.prefixes):
            return True
        if not self.globs:
            return False
        parts = PurePosixPath(path).parts
        return any(
            fnmatchcase(path, pattern) or any(fnmatchcase(part, pattern) for part in parts)
            for pattern in self.globs
        )


@dataclass(slots=True)
class _Normalization:
    source_root: Path
    include_paths: _PathPatterns | None
    exclude_paths: _PathPatterns
    maximum_candidates: int
    results: _Results = field(default_factory=_Results)

    def add(self, run: _Run, raw: _Result) -> None:
        candidate = _normalize_result(
            raw,
            source_root=self.source_root,
            include_paths=self.include_paths,
            exclude_paths=self.exclude_paths,
        )
        if candidate is _Excluded.BY_PATH:
            run.results.excluded_count += 1
        elif isinstance(candidate, str):
            run.results.invalid_reasons[candidate] += 1
        elif len(self.results.candidates) + len(run.results.candidates) >= self.maximum_candidates:
            run.results.omitted_count += 1
        else:
            run.results.candidates.append(candidate)


def parse_sarif(
    stream: BinaryIO,
    *,
    source_root: Path,
    include_paths: tuple[str, ...],
    exclude_paths: tuple[str, ...],
    default_exclude_paths: tuple[str, ...],
    maximum_candidates: int,
) -> SarifParseResult:
    """Read only the stable SARIF fields used by Flameox's candidate projection.

    The native report remains the authority for extensions and provider-specific
    detail. This parser deliberately streams result objects and never copies
    arbitrary `properties` values into normalized evidence.
    """
    normalization = _Normalization(
        source_root=source_root,
        include_paths=_PathPatterns(include_paths) if include_paths else None,
        exclude_paths=_PathPatterns(
            exclude_paths if include_paths else exclude_paths + default_exclude_paths
        ),
        maximum_candidates=maximum_candidates,
    )
    document, parse_error = _stream_document(stream, normalization)
    return _normalize_document(
        document,
        normalization=normalization,
        parse_error=parse_error,
    )


def _stream_document(
    stream: BinaryIO, normalization: _Normalization
) -> tuple[_Document, str | None]:
    document = _Document()
    parse_error: str | None = None
    try:
        for prefix, event, value in parse_json_events(stream):
            if _consume_document_event(document, normalization, prefix, event, value):
                continue
            run = document.current_run
            if run is not None and run.current_result is not None:
                _consume_result_event(run.current_result, prefix, event, value)
                if prefix == _RESULT_PREFIX and event == "end_map":
                    normalization.add(run, run.current_result)
                    run.current_result = None
        if not document.runs_seen:
            raise _SarifStructureError("SARIF runs array is missing")
    except (DuplicateJsonKeyError, _SarifStructureError) as error:
        parse_error = str(error)
    except OSError:
        parse_error = "the report could not be read"
    except (JSONError, InvalidOperation, ValueError):
        parse_error = "the report contains invalid or incomplete SARIF data"
    _finish_run(document, normalization)
    return document, parse_error


def _consume_document_event(
    document: _Document,
    normalization: _Normalization,
    prefix: JsonLocation,
    event: str,
    value: object,
) -> bool:
    if prefix == () and event == "start_map":
        document.root = _RootPhase.OPEN
        return True
    if prefix == () and event == "end_map":
        document.root = _RootPhase.CLOSED
        return True
    if prefix in {("runs",), ("runs", None, "results")}:
        if event not in {"start_array", "end_array"}:
            raise _SarifStructureError("SARIF runs and results must be arrays")
        if prefix == ("runs",) and event == "start_array":
            document.runs_seen = True
    if prefix in {("runs", None), _RESULT_PREFIX} and event not in {
        "start_map",
        "end_map",
        "map_key",
    }:
        raise _SarifStructureError("SARIF run and result entries must be objects")
    if prefix == ("version",):
        document.version = value if event == "string" and isinstance(value, str) else None
        return True
    if prefix == ("runs", None) and event == "start_map":
        document.current_run_index += 1
        document.current_run = _Run()
        return True
    if prefix == ("runs", None) and event == "end_map":
        _finish_run(document, normalization)
        return True
    if prefix == ("runs", None, "tool", "driver", "name"):
        _set_run_text(document.current_run, "name", event, value)
        return True
    if prefix == ("runs", None, "tool", "driver", "version"):
        _set_run_text(document.current_run, "version", event, value)
        return True
    if prefix[:3] == ("runs", None, "invocations"):
        _observe_invocation(document, prefix[3:], event, value)
        return True
    if prefix == _RESULT_PREFIX and event == "start_map":
        assert document.current_run is not None
        document.current_run.current_result = _Result(
            run_index=document.current_run_index,
            result_index=document.current_run.result_count,
        )
        document.current_run.result_count += 1
        return True
    return False


def _observe_invocation(
    document: _Document, location: JsonLocation, event: str, value: object
) -> None:
    if (location == () and event not in {"start_array", "end_array"}) or (
        location == (None,) and event not in {"start_map", "end_map", "map_key"}
    ):
        document.invocation_issues.add(_InvocationIssue.STRUCTURE)
    elif location == (None, "executionSuccessful"):
        if event != "boolean":
            document.invocation_issues.add(_InvocationIssue.SUCCESS)
        elif value is False:
            document.unsuccessful_invocations += 1
    elif location == (None, "exitCode"):
        code = _integer(value) if event == "number" else None
        if code is None:
            document.invocation_issues.add(_InvocationIssue.EXIT_CODE)
        elif len(document.exit_codes) < 2:
            document.exit_codes.add(code)


def _finish_run(document: _Document, normalization: _Normalization) -> None:
    run = document.current_run
    if run is None:
        return
    document.result_count += run.result_count
    results = normalization.results
    if run.current_result is not None:
        results.invalid_reasons["the result did not finish before parsing stopped"] += 1
    if run.name is not None:
        results.candidates.extend(run.results.candidates)
        results.invalid_reasons.update(run.results.invalid_reasons)
        results.omitted_count += run.results.omitted_count
        results.excluded_count += run.results.excluded_count
        if len(document.analyzers) < _MAX_ANALYZERS:
            document.analyzers.append(SarifAnalyzer(name=run.name, version=run.version))
        else:
            document.analyzers_omitted_count += 1
        if run.analyzer_field_truncated:
            document.analyzer_truncation_count += 1
    else:
        completed = run.result_count - int(run.current_result is not None)
        if completed:
            results.invalid_reasons["the run has no SARIF tool driver identity"] += completed
    document.current_run = None


def _normalize_document(
    document: _Document,
    *,
    normalization: _Normalization,
    parse_error: str | None,
) -> SarifParseResult:
    limitations: list[str] = []
    if document.root is _RootPhase.UNSEEN or document.version != "2.1.0":
        limitations.append("Only provider-native SARIF 2.1.0 reports can be normalized.")
        return SarifParseResult(
            supported=False,
            complete=parse_error is None and document.root is _RootPhase.CLOSED,
            candidates=(),
            analyzers=(),
            exit_status=None,
            coverage=SarifCoverage(
                result_count=document.result_count,
                normalized_count=0,
                excluded_count=0,
                invalid_count=document.result_count,
                omitted_count=0,
            ),
            limitations=tuple(limitations),
        )
    if parse_error is not None:
        limitations.append(f"SARIF parsing stopped before the document ended: {parse_error}")
    elif document.root is not _RootPhase.CLOSED:
        limitations.append("SARIF parsing stopped before the document ended.")
    results = normalization.results

    for reason, count in sorted(results.invalid_reasons.items()):
        limitations.append(f"{count} SARIF result(s) were not normalized: {reason}.")
    if results.omitted_count:
        limitations.append(
            f"{results.omitted_count} SARIF result(s) exceeded the configured "
            "normalized-evidence limit."
        )
    if document.analyzers_omitted_count:
        limitations.append(
            f"{document.analyzers_omitted_count} SARIF analyzer provenance record(s) were "
            f"omitted after the {_MAX_ANALYZERS}-analyzer bound."
        )
    if document.analyzer_truncation_count:
        limitations.append(
            f"{document.analyzer_truncation_count} SARIF analyzer identity record(s) contained "
            f"fields truncated to {_MAX_ANALYZER_FIELD_LENGTH} characters."
        )
    valid_codes = not document.invocation_issues.intersection(
        {_InvocationIssue.STRUCTURE, _InvocationIssue.EXIT_CODE}
    )
    exit_status = (
        next(iter(document.exit_codes)) if valid_codes and len(document.exit_codes) == 1 else None
    )
    if document.unsuccessful_invocations:
        limitations.append(
            f"{document.unsuccessful_invocations} SARIF invocation(s) reported unsuccessful "
            "execution."
        )
    limitations.extend(
        issue.value for issue in _InvocationIssue if issue in document.invocation_issues
    )
    if len(document.exit_codes) > 1:
        limitations.append("SARIF runs reported multiple analyzer exit statuses.")
    return SarifParseResult(
        supported=True,
        complete=(
            parse_error is None
            and document.root is _RootPhase.CLOSED
            and document.unsuccessful_invocations == 0
            and not document.invocation_issues
        ),
        candidates=tuple(results.candidates),
        analyzers=tuple(document.analyzers),
        exit_status=exit_status,
        coverage=SarifCoverage(
            result_count=document.result_count,
            normalized_count=len(results.candidates),
            excluded_count=results.excluded_count,
            invalid_count=results.invalid_reasons.total(),
            omitted_count=results.omitted_count,
        ),
        limitations=tuple(limitations),
    )


def _set_run_text(
    run: _Run | None,
    field_name: str,
    event: str,
    value: object,
) -> None:
    if event != "string" or not isinstance(value, str) or not value:
        return
    if run is not None:
        setattr(run, field_name, value[:_MAX_ANALYZER_FIELD_LENGTH])
        if len(value) > _MAX_ANALYZER_FIELD_LENGTH:
            run.analyzer_field_truncated = True


def _observe_location_entry(result: _Result, event: str) -> None:
    if event in {"map_key", "end_array"}:
        return
    if event == "end_map":
        result.current_location_index = None
        return
    if event == "start_map":
        result.current_location_index = result.location_count
    elif result.location_count == 0:
        result.field_errors.add("the first location is not an object")
    result.location_count += 1


def _consume_result_event(result: _Result, prefix: JsonLocation, event: str, value: object) -> None:
    if prefix == _LOCATION_PREFIX:
        _observe_location_entry(result, event)
        return
    if prefix == _RESULT_PREFIX and event == "end_map":
        return
    if prefix == (*_RESULT_PREFIX, "ruleId"):
        result.rule_id = _result_text(result, "rule ID", event, value, _MAX_IDENTIFIER_LENGTH)
    elif prefix == (*_RESULT_PREFIX, "level"):
        result.level = _result_text(result, "level", event, value, _MAX_IDENTIFIER_LENGTH)
    elif prefix == (*_RESULT_PREFIX, "message", "text"):
        result.message_text = _result_text(result, "message", event, value, _MAX_MESSAGE_LENGTH)
    elif prefix == (*_RESULT_PREFIX, "message", "markdown"):
        result.message_markdown = _result_text(result, "message", event, value, _MAX_MESSAGE_LENGTH)
    elif prefix == (*_RESULT_PREFIX, "guid"):
        result.guid = _result_text(result, "guid", event, value, _MAX_IDENTIFIER_LENGTH)
    elif (
        len(prefix) == len(_RESULT_PREFIX) + 2
        and prefix[:-2] == _RESULT_PREFIX
        and prefix[-2] in {"partialFingerprints", "fingerprints"}
        and isinstance(prefix[-1], str)
    ):
        fingerprint = _result_text(
            result,
            "provider fingerprint",
            event,
            value,
            _MAX_IDENTIFIER_LENGTH,
        )
        if fingerprint is not None:
            name = prefix[-1]
            assert isinstance(name, str)
            if len(name) <= _MAX_IDENTIFIER_LENGTH and (
                result.fingerprint_name is None
                or (name, fingerprint) < (result.fingerprint_name, result.fingerprint_value or "")
            ):
                result.fingerprint_name = name
                result.fingerprint_value = fingerprint
    elif prefix == (*_RESULT_PREFIX, "properties", "confidence"):
        confidence = _confidence(value) if event in {"number", "string"} else None
        if confidence is not None:
            result.confidence = confidence
        elif event != "null":
            result.field_errors.add(
                "provider confidence is not a 0-to-1 number or recognized label"
            )
    elif result.current_location_index == 0:
        _consume_first_location_event(result, prefix, event, value)


def _consume_first_location_event(
    result: _Result, prefix: JsonLocation, event: str, value: object
) -> None:
    if prefix == (*_LOCATION_PREFIX, "physicalLocation", "artifactLocation", "uri"):
        result.uri = _result_text(result, "artifact URI", event, value, _MAX_MESSAGE_LENGTH)
    elif prefix == (*_LOCATION_PREFIX, "physicalLocation", "artifactLocation", "uriBaseId"):
        result.uri_base_id = _result_text(
            result,
            "artifact URI base",
            event,
            value,
            _MAX_IDENTIFIER_LENGTH,
        )
    elif prefix == (*_LOCATION_PREFIX, "physicalLocation", "region", "startLine"):
        result.start_line = _position(result, "start line", event, value)
    elif prefix == (*_LOCATION_PREFIX, "physicalLocation", "region", "startColumn"):
        result.start_column = _position(result, "start column", event, value)
    elif prefix == (*_LOCATION_PREFIX, "physicalLocation", "region", "endLine"):
        result.end_line = _position(result, "end line", event, value)
    elif prefix == (*_LOCATION_PREFIX, "physicalLocation", "region", "endColumn"):
        result.end_column = _position(result, "end column", event, value)


def _result_text(
    result: _Result,
    label: str,
    event: str,
    value: object,
    maximum_length: int,
) -> str | None:
    if event != "string" or not isinstance(value, str) or not value:
        result.field_errors.add(f"{label} is not a non-empty string")
        return None
    if len(value) > maximum_length:
        result.field_errors.add(f"{label} exceeds its bounded length")
        return None
    return value


def _position(result: _Result, label: str, event: str, value: object) -> int | None:
    parsed = _integer(value) if event == "number" else None
    if parsed is None or parsed < 1:
        result.field_errors.add(f"{label} is not a positive integer")
        return None
    return parsed


def _integer(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, Decimal) and value.is_finite():
        digit_limit = sys.get_int_max_str_digits() or sys.int_info.default_max_str_digits
        if value.adjusted() < digit_limit and value == value.to_integral_value():
            return int(value)
    return None


def _confidence(value: object) -> float | str | None:
    # SmokingGun labels describe evidence quality, not probabilities.
    if isinstance(value, str) and value in {"candidate", "type-informed", "verified", "unknown"}:
        return value
    if isinstance(value, bool) or not isinstance(value, int | float | Decimal):
        return None
    return float(value) if 0 <= value <= 1 else None


def _normalize_result(
    raw: _Result,
    *,
    source_root: Path,
    include_paths: _PathPatterns | None,
    exclude_paths: _PathPatterns,
) -> SarifCandidate | str | _Excluded:
    if raw.field_errors:
        return "; ".join(sorted(raw.field_errors))
    message = raw.message_text or raw.message_markdown
    if message is None:
        return "the result has no bounded message"
    relative_path, path_error = _relative_source_path(raw.uri, raw.uri_base_id, source_root)
    if relative_path is None:
        return path_error
    if exclude_paths.matches(relative_path) or (
        include_paths is not None and not include_paths.matches(relative_path)
    ):
        return _Excluded.BY_PATH
    if raw.start_line is None:
        if any(value is not None for value in (raw.end_line, raw.start_column, raw.end_column)):
            return "line and column coordinates require a start line"
    elif raw.end_line is not None and raw.end_line < raw.start_line:
        return "end line precedes start line"
    elif (
        raw.end_line in {None, raw.start_line}
        and raw.end_column is not None
        and raw.end_column < (raw.start_column or 1)
    ):
        return "end column precedes start column on the same line"
    return SarifCandidate(
        run_index=raw.run_index,
        result_index=raw.result_index,
        rule_id=raw.rule_id,
        level=raw.level,
        message=message,
        relative_path=relative_path,
        start_line=raw.start_line,
        start_column=raw.start_column,
        end_line=raw.end_line,
        end_column=raw.end_column,
        provider_fingerprint=raw.guid or raw.fingerprint_value,
        provider_confidence=raw.confidence,
    )


def _relative_source_path(
    uri: str | None,
    uri_base_id: str | None,
    source_root: Path,
) -> tuple[str | None, str]:
    if uri is None:
        return None, "the result has no physical artifact URI"
    if uri_base_id not in {None, "SRCROOT"}:
        return None, "the result uses an unsupported URI base"
    if re.search(r"%(?![0-9a-fA-F]{2})", uri):
        return None, "the result URI contains a malformed percent escape"
    # urlsplit silently strips ASCII tab and newline characters and leading spaces.
    if uri.startswith(" ") or re.search(r"[\x00-\x1f\x7f]", uri):
        return None, "the result URI contains an unescaped control or leading space"
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return None, "the result has a malformed artifact URI"
    if parsed.scheme not in {"", "file"} or parsed.netloc not in {"", "localhost"}:
        return None, "the result URI is not a local source path"
    if "?" in uri or "#" in uri:
        return None, "the result URI contains a query or fragment"
    try:
        raw_path = unquote(parsed.path if parsed.scheme == "file" else uri, errors="strict")
    except UnicodeDecodeError:
        return None, "the result URI is not valid UTF-8"
    if not raw_path or "\x00" in raw_path or "\\" in raw_path:
        return None, "the result URI is not a normalized source path"
    lexical = PurePosixPath(raw_path)
    if ".." in lexical.parts:
        return None, "the result URI traverses outside the source root"
    candidate = Path(raw_path) if lexical.is_absolute() else source_root / lexical
    try:
        resolved = resolve_allowing_missing(candidate)
        relative = resolved.relative_to(source_root)
    except ValueError:
        return None, "the result URI is outside the declared source root"
    except (OSError, RuntimeError):
        return None, "the result URI cannot be resolved"
    return relative.as_posix(), ""
