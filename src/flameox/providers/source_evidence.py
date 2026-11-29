from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flameox.adapters.sarif import DEFAULT_EXCLUDE_PATHS, parse_sarif
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure
from flameox.source_files import NativeSource
from flameox.workers.coverage_contract import COVERAGE_WORKER, CoverageWorkerRequest
from flameox.workers.harness import IsolatedWorkerHarness


class SourceEvidenceProvider:
    """Bounded projections for native coverage.py and SARIF artifacts."""

    def __init__(self, harness: IsolatedWorkerHarness) -> None:
        self.harness = harness

    def analyze(
        self,
        operation: str,
        source: NativeSource,
        arguments: Mapping[str, Any],
        *,
        max_rows: int,
        timeout_seconds: float,
        maximum_rss_bytes: int,
        maximum_output_bytes: int,
    ) -> ProviderAnalysis | None:
        if operation == "summarize_coverage" and source.format == "coverage":
            result = self.harness.run_typed_sync(
                COVERAGE_WORKER,
                CoverageWorkerRequest(
                    artifact_path=str(source.path),
                    max_rows=max_rows,
                ),
                timeout_seconds=timeout_seconds,
                maximum_rss_bytes=maximum_rss_bytes,
                maximum_writable_growth_bytes=maximum_output_bytes,
            )
            observed = result.line_count + result.arc_count
            return ProviderAnalysis(
                provider_id="coverage.py",
                provider_version=result.reader_version,
                blocks=[
                    {
                        "type": "metrics",
                        "values": {
                            "file_count": result.file_count,
                            "line_count": result.line_count,
                            "arc_count": result.arc_count,
                        },
                    },
                    {"type": "table", "rows": [dict(row) for row in result.rows]},
                ],
                rows_observed=observed,
                complete=not result.truncated,
                limitations=list(result.limitations),
            )
        if operation != "inspect_performance_candidates" or source.format != "sarif":
            return None
        try:
            source_root = Path(arguments["source_root"]).resolve()
        except (OSError, RuntimeError) as error:
            raise ProviderFailure(
                "INVALID_INPUT", "The SARIF source root cannot be resolved"
            ) from error
        with source.open_verified() as stream:
            parsed = parse_sarif(
                stream,
                source_root=source_root,
                include_paths=tuple(arguments.get("include_paths", ())),
                exclude_paths=tuple(arguments.get("exclude_paths", ())),
                default_exclude_paths=DEFAULT_EXCLUDE_PATHS,
                maximum_candidates=max_rows,
            )
        if not parsed.supported:
            raise ProviderFailure("UNSUPPORTED_FORMAT", "Only SARIF 2.1.0 is supported")
        coverage = parsed.coverage
        rows = [asdict(candidate) for candidate in parsed.candidates]
        return ProviderAnalysis(
            provider_id="sarif",
            provider_version="2.1.0",
            blocks=[
                {
                    "type": "metrics",
                    "values": {
                        "result_count": coverage.result_count,
                        "normalized_count": coverage.normalized_count,
                        "excluded_count": coverage.excluded_count,
                        "invalid_count": coverage.invalid_count,
                        "omitted_count": coverage.omitted_count,
                        "exit_status": parsed.exit_status,
                        "analyzers": [asdict(analyzer) for analyzer in parsed.analyzers],
                    },
                },
                {"type": "table", "rows": rows},
            ],
            rows_observed=coverage.normalized_count + coverage.omitted_count,
            complete=coverage.omitted_count == 0,
            source_complete=parsed.complete,
            limitations=list(parsed.limitations),
        )
