from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.providers.aiperf import AIPerfProvider
from flameox.providers.contracts import ProviderFailure
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import NativeSource, sha256_file
from flameox.workers.aiperf_contract import AIPERF_WORKER, AIPerfWorkerRequest
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.input_file import WorkerInputFile


@pytest.mark.process
@pytest.mark.parametrize(
    ("row_cap", "declared", "written", "extra", "expected_error"),
    [
        (2, 0, 0, False, None),
        (2, 2, 2, False, None),
        (2, 2, 1, False, "count"),
        (2, 0, 0, True, "count"),
        (2, 1, 1, True, "count"),
        (2, 3, 3, False, "limit"),
    ],
)
def test_aiperf_admits_rows_within_both_the_request_and_worker_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    row_cap: int,
    declared: int,
    written: int,
    extra: bool,
    expected_error: str | None,
) -> None:
    worker = replace(AIPERF_WORKER, module="projection_fixture")
    monkeypatch.setattr("flameox.providers.aiperf.AIPERF_WORKER", worker)
    (tmp_path / "projection_fixture.py").write_text(
        """import hashlib
import json
from pathlib import Path
from flameox.workers.aiperf_contract import AIPERF_WORKER, AIPerfWorkerResult
from flameox.workers.protocol import (
    WorkerApplication, WorkerFailureKind, WorkerOutputFile, run_typed_worker,
)


def project(request, root):
    fixture = json.loads(Path(request.source.path).read_bytes())
    rows = b''.join(row.encode() + b'\\n' for row in fixture['rows'])
    output = root / 'projection.jsonl'
    output.write_bytes(rows)
    return AIPerfWorkerResult(
        output=WorkerOutputFile(
            role='request_projection', relative_path=output.name,
            media_type='application/x-ndjson', byte_length=len(rows),
            sha256='sha256:' + hashlib.sha256(rows).hexdigest(),
        ),
        row_count=fixture['count'], truncated=False, aiperf_version='fixture',
    )


raise SystemExit(run_typed_worker(WorkerApplication(
    definition=AIPERF_WORKER, handler=project, invalid_failure=WorkerFailureKind.INPUT_MALFORMED,
    invalid_message='Invalid test projection', caught=(ValueError, OSError),
)))
"""
    )
    rows = [
        json.dumps(
            {
                "line_index": i,
                "source_request_id": f"sample-{i}",
                "input_tokens": 1,
                "output_tokens": 1,
                "observed_started_ns": i,
                "outcome": "succeeded",
            }
        )
        for i in range(written)
    ]
    if extra:
        rows.append("incomplete extra row")
    source = tmp_path / "fixture.json"
    source.write_text(json.dumps({"count": declared, "rows": rows}))
    digest, size = sha256_file(source)
    provider = AIPerfProvider(
        IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    )

    def analyze() -> None:
        result = provider.analyze(
            NativeSource(source, digest, size, "aiperf", None, "input"),
            max_rows=row_cap,
            timeout_seconds=10,
            maximum_rss_bytes=256 * 1024 * 1024,
            maximum_output_bytes=1024 * 1024,
        )
        assert result.rows_observed == declared
        assert len(result.blocks[1]["rows"]) == declared

    if expected_error is None:
        analyze()
    else:
        with pytest.raises(ProviderFailure) as failure:
            analyze()
        if expected_error == "limit":
            assert failure.value.code == "LIMIT_EXCEEDED"
            assert "row budget" in failure.value.message
        else:
            assert failure.value.code == "DECODE_FAILURE"
            assert "count contradicts" in failure.value.message
    assert not list((tmp_path / "artifact-workers").iterdir())


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("revision", ["tail", "invalid_prefix"])
@settings(max_examples=4, deadline=None)
@given(padding=st.integers(min_value=262_144, max_value=393_216))
@example(padding=262_144)
def test_aiperf_verifies_native_bytes_when_normalization_stops_early(
    padding: int, revision: str
) -> None:
    pytest.importorskip("aiperf")
    native = {
        "metadata": {
            "session_num": 1,
            "request_start_ns": 1,
            "request_end_ns": 2,
            "worker_id": "0",
            "record_processor_id": "0",
            "benchmark_phase": "profiling",
        },
        "metrics": {
            "input_sequence_length": {"value": 1, "unit": "tokens"},
            "output_sequence_length": {"value": 1, "unit": "tokens"},
        },
    }
    admitted = json.dumps(native).encode() + b"\na record beyond the row cap\n" + b" " * padding
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile_export.jsonl"
        path.write_bytes(admitted)
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        request = AIPerfWorkerRequest(
            source=WorkerInputFile(
                path=str(path),
                sha256=hashlib.sha256(admitted).hexdigest(),
                byte_length=len(admitted),
            ),
            max_rows=1,
            max_line_bytes=1024,
        )
        result = harness.run_typed_sync(AIPERF_WORKER, request)
        assert result.truncated and result.row_count == 1

        path.write_bytes(admitted[:-1] + b"\t" if revision == "tail" else b"!" + admitted[1:])
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(AIPERF_WORKER, request)
        assert failure.value.code == ErrorCode.MISSING_OR_CHANGED_INPUT
        assert not list((root / "artifact-workers").iterdir())
