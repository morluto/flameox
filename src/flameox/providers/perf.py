"""Project native perf callchains and collapsed stack files into self-sample counts."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO

from flameox.filesystem import open_binary
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure

# Request the offset explicitly. It delimits the symbol even when its name ends in
# "+0x..." or " (inlined)". DSO names have no escaping in the default text format.
PERF_SCRIPT_FIELDS = "ip,sym,symoff"
_CALLCHAIN_FRAME = re.compile(
    r"(?:0x)?[0-9a-fA-F]+ "
    r"(?:(?P<symbol>.+)\+0x[0-9a-fA-F]+(?:/0x[0-9a-fA-F]+)?"
    r"|(?P<unresolved>\[(?:unknown|(?:0x)?[0-9a-fA-F]+)\]|\(cookie\)))"
    r"(?: \(inlined\))?"
)

_MAX_FRAMES = 100_000
_MAX_LINE_BYTES = 256 * 1024


def _lines(stream: BinaryIO) -> Iterator[str]:
    try:
        while raw := stream.readline(_MAX_LINE_BYTES + 1):
            if len(raw) > _MAX_LINE_BYTES:
                raise ProviderFailure("LIMIT_EXCEEDED", "Perf stack line is too large")
            yield raw.decode("utf-8").rstrip("\r\n")
    except UnicodeDecodeError as error:
        raise ProviderFailure("DECODE_FAILURE", "Perf stacks must be UTF-8") from error


def _collapsed_leaves(stream: BinaryIO) -> Iterator[tuple[str, int]]:
    for raw in _lines(stream):
        line = raw.strip()
        if not line:
            continue
        stack, separator, count = line.rpartition(" ")
        if not separator or not count.isdigit() or not stack:
            raise ProviderFailure("DECODE_FAILURE", "Collapsed perf stack is invalid")
        leaf = stack.rstrip(";").rpartition(";")[2]
        if not leaf:
            raise ProviderFailure("DECODE_FAILURE", "Collapsed perf stack has no frames")
        try:
            weight = int(count)
        except ValueError as error:
            raise ProviderFailure(
                "DECODE_FAILURE", "Collapsed perf sample count is invalid"
            ) from error
        yield leaf, weight


def _script_leaves(stream: BinaryIO) -> Iterator[tuple[str, int]]:
    inside_callchain = False
    for raw in _lines(stream):
        if not raw.strip():
            inside_callchain = False
            continue
        # perf script indents callchain entries with a tab, and prefixes a
        # standalone sampled instruction pointer with a space.
        callchain_entry = raw.startswith("\t")
        frame = _CALLCHAIN_FRAME.fullmatch(raw.strip())
        if frame is None or not (callchain_entry or raw.startswith(" ")):
            raise ProviderFailure(
                "DECODE_FAILURE", "perf script returned an unsupported CPU sample frame"
            )
        if not inside_callchain or not callchain_entry:
            yield frame["symbol"] or frame["unresolved"], 1
        inside_callchain = callchain_entry


def _rank(
    samples: Iterable[tuple[str, int]],
    *,
    max_rows: int,
    provider: str,
    version: str,
    limitations: list[str],
) -> ProviderAnalysis:
    counts: Counter[str] = Counter()
    for leaf, weight in samples:
        counts[leaf] += weight
        if len(counts) > _MAX_FRAMES:
            raise ProviderFailure("LIMIT_EXCEEDED", "Perf frame count exceeds the limit")
    rows = [
        {"function": name, "self_samples": count, "unit": "samples"}
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:max_rows]
    ]
    return ProviderAnalysis(
        provider_id=provider,
        provider_version=version,
        blocks=[
            {
                "type": "metrics",
                "values": {"frame_count": len(counts), "sample_count": counts.total()},
            },
            {"type": "table", "rows": rows},
        ],
        rows_observed=len(counts),
        complete=len(counts) <= max_rows,
        limitations=limitations,
    )


def rank_collapsed_stacks(path: Path, *, max_rows: int) -> ProviderAnalysis:
    with open_binary(path) as stream:
        return _rank(
            _collapsed_leaves(stream),
            max_rows=max_rows,
            provider="perf-collapsed",
            version="collapsed-stacks-v1",
            limitations=[
                "Input must be collapsed perf stacks, not raw perf.data or perf script output."
            ],
        )


def rank_script_output(stream: BinaryIO, *, max_rows: int, version: str) -> ProviderAnalysis:
    result = _rank(
        _script_leaves(stream),
        max_rows=max_rows,
        provider="perf-script",
        version=version,
        limitations=[
            "Each sample is attributed to its instruction pointer or the first callchain frame."
        ],
    )
    if not result.rows_observed:
        raise ProviderFailure("DECODE_FAILURE", "perf script returned no stack samples")
    return result
