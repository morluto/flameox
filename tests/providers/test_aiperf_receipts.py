from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from flameox.providers.aiperf import AIPerfProvider
from flameox.providers.contracts import ProviderFailure
from flameox.workers.aiperf_contract import AIPERF_WORKER
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig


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
    fixture = json.loads(Path(request.artifact_path).read_bytes())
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
    provider = AIPerfProvider(
        IsolatedWorkerHarness(WorkerRuntimeConfig(tmp_path, tmp_path, tmp_path))
    )

    def analyze() -> None:
        result = provider.analyze(
            source,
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
