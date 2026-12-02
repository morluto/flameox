from __future__ import annotations

import errno
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.execution import ExecutionRequest
from flameox.providers.aiperf import AIPerfProvider
from flameox.providers.contracts import ProviderFailure
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
from flameox.runtime_errors import DomainError, ErrorCode
from flameox.source_files import NativeSource, sha256_file
from flameox.workers.aiperf_contract import AIPERF_WORKER, AIPerfWorkerRequest, AIPerfWorkerResult
from flameox.workers.harness import IsolatedWorkerHarness, WorkerRuntimeConfig
from flameox.workers.input_file import WorkerInputFile
from flameox.workers.protocol import (
    TYPED_WORKER_RESPONSE,
    TypedWorkerResponse,
    WorkerExitCode,
    WorkerFailed,
    WorkerFailureKind,
    WorkerRequestEnvelope,
    WorkerSucceeded,
)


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
import subprocess
import sys
from pathlib import Path
from typing import Any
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
        row_count=fixture['count'], truncated=False, aiperf_version='1.0',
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
            max_projection_bytes=1024,
        )
        result = harness.run_typed_sync(AIPERF_WORKER, request)
        assert result.truncated and result.row_count == 1

        path.write_bytes(admitted[:-1] + b"\t" if revision == "tail" else b"!" + admitted[1:])
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(AIPERF_WORKER, request)
        assert failure.value.code == ErrorCode.MISSING_OR_CHANGED_INPUT
        assert not list((root / "artifact-workers").iterdir())


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("revision", ["tail", "invalid_prefix"])
def test_aiperf_verifies_native_bytes_before_reporting_projection_budget(
    revision: str,
) -> None:
    pytest.importorskip("aiperf")
    admitted = json.dumps(_native_record()).encode() + b"\n" + b" " * 32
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
            max_rows=8,
            max_line_bytes=1024,
            max_projection_bytes=1,
        )
        path.write_bytes(admitted[:-1] + b"\t" if revision == "tail" else b"!" + admitted[1:])
        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(AIPERF_WORKER, request)
        assert failure.value.code == ErrorCode.MISSING_OR_CHANGED_INPUT
        assert not list((root / "artifact-workers").iterdir())


def _native_record() -> dict[str, Any]:
    return {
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


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("occupied", [None, "projection.tmp", "projection.jsonl"])
@settings(max_examples=4, deadline=None)
@given(
    request_id=st.text(alphabet="aé中", min_size=1, max_size=32),
    row_count=st.integers(1, 3),
    margin=st.integers(-1, 1),
)
@example(request_id="é中", row_count=2, margin=-1)
@example(request_id="é中", row_count=2, margin=0)
def test_aiperf_worker_publishes_within_budget_and_preserves_occupied_paths(
    occupied: str | None, request_id: str, row_count: int, margin: int
) -> None:
    pytest.importorskip("aiperf")
    native = _native_record()
    native["metadata"]["x_request_id"] = request_id
    raw = (json.dumps(native).encode() + b"\n") * row_count
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "profile_export.jsonl"
        artifact.write_bytes(raw)
        source = WorkerInputFile(
            path=str(artifact), sha256=hashlib.sha256(raw).hexdigest(), byte_length=len(raw)
        )

        def project(
            job: Path, maximum_bytes: int, *, occupied: str | None = None
        ) -> tuple[int, TypedWorkerResponse]:
            job.mkdir()
            if occupied is not None:
                (job / occupied).write_bytes(request_id.encode())
            input_path, output_path = job / "request.json", job / "response.json"
            request = AIPerfWorkerRequest(
                source=source,
                max_rows=row_count,
                max_line_bytes=4096,
                max_projection_bytes=maximum_bytes,
            )
            input_path.write_text(
                WorkerRequestEnvelope(
                    request_id="a" * 32,
                    operation=AIPERF_WORKER.operation,
                    implementation=AIPERF_WORKER.implementation,
                    payload=request.model_dump(mode="json"),
                ).model_dump_json()
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    AIPERF_WORKER.module,
                    "--request",
                    str(input_path),
                    "--response",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            assert output_path.is_file(), result.stderr
            return result.returncode, TYPED_WORKER_RESPONSE.validate_json(output_path.read_bytes())

        baseline = root / "baseline"
        exit_code, response = project(baseline, 4096)
        assert exit_code == WorkerExitCode.SUCCESS
        assert isinstance(response, WorkerSucceeded)
        receipt = AIPerfWorkerResult.model_validate(response.payload)
        assert receipt.row_count == row_count
        projection_name = receipt.output.relative_path
        projected = (baseline / projection_name).read_bytes()
        assert len(projected) == receipt.output.byte_length
        assert [json.loads(line)["provider_request_id"] for line in projected.splitlines()] == [
            request_id
        ] * row_count

        candidate = root / "candidate"
        maximum_bytes = len(projected) + (margin if occupied is None else 0)
        exit_code, response = project(candidate, maximum_bytes, occupied=occupied)
        if occupied is not None:
            assert (candidate / occupied).read_bytes() == request_id.encode()
        if occupied == projection_name:
            assert exit_code == WorkerExitCode.FAILURE
            assert isinstance(response, WorkerFailed)
            assert response.failure.kind is WorkerFailureKind.IO_FAILURE
        elif occupied is None and margin < 0:
            assert exit_code == WorkerExitCode.FAILURE
            assert isinstance(response, WorkerFailed)
            assert response.failure.kind is WorkerFailureKind.ROW_OR_OUTPUT_LIMIT
            assert sorted(path.name for path in candidate.iterdir()) == [
                "request.json",
                "response.json",
            ]
        else:
            assert exit_code == WorkerExitCode.SUCCESS
            assert isinstance(response, WorkerSucceeded)
            assert (candidate / projection_name).read_bytes() == projected


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("stage", ["open", "publish", "cleanup"])
@settings(max_examples=3, deadline=None)
@given(reason=st.sampled_from((errno.EACCES, errno.ENOSPC, errno.EIO)))
@example(reason=errno.ENOSPC)
def test_aiperf_projection_io_preserves_the_primary_failure(stage: str, reason: int) -> None:
    pytest.importorskip("aiperf")
    raw = json.dumps(_native_record()).encode() + b"\n "
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        source = root / "profile_export.jsonl"
        source.write_bytes(raw)
        marker = root / "projection-fault"
        fault = f"""import os
import sys
from pathlib import Path
from flameox.workers.aiperf import main

stage = {stage!r}
job = Path(sys.argv[sys.argv.index("--response") + 1]).parent
publication = "rename" if os.name == "nt" else "link"
original_open, original_commit, original_unlink = os.open, getattr(os, publication), os.unlink
projection_stage = None

def fail():
    Path({str(marker)!r}).touch()
    raise OSError({reason!r}, "controlled projection failure")

def open_path(path, flags, *args, **kwargs):
    global projection_stage
    if projection_stage is None and flags & os.O_CREAT and flags & os.O_EXCL:
        directory = kwargs.get("dir_fd")
        identity = os.fstat(directory) if directory is not None else None
        if directory is None:
            in_job = Path(path).is_relative_to(job)
        else:
            in_job = any(entry.is_dir() and os.path.samestat(entry.stat(), identity)
                         for entry in job.iterdir())
        if in_job:
            projection_stage = (Path(path), identity)
            if stage == "open":
                fail()
    return original_open(path, flags, *args, **kwargs)

def commit_path(source, target, **kwargs):
    if Path(target).name == "projection.jsonl":
        fail()
    return original_commit(source, target, **kwargs)

def unlink_path(path, **kwargs):
    if projection_stage is not None:
        staged_path, staged_directory = projection_stage
        directory = kwargs.get("dir_fd")
        same_directory = (staged_directory is None if directory is None else
                          staged_directory is not None and os.path.samestat(
                              staged_directory, os.fstat(directory)))
        if Path(path) == staged_path and same_directory:
            fail()
    return original_unlink(path, **kwargs)

os.open = open_path
if stage == "publish":
    setattr(os, publication, commit_path)
elif stage == "cleanup":
    os.unlink = unlink_path
raise SystemExit(main())
"""
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        make_request = runtime.workers._execution_request
        revision = raw[:-1] + b"\t" if stage == "cleanup" else raw

        def inject(module: str, *args: Any, **kwargs: Any) -> ExecutionRequest:
            request = make_request(module, *args, **kwargs)
            assert module == AIPERF_WORKER.module
            source.write_bytes(revision)
            return request.model_copy(
                update={"argv": (request.argv[0], "-c", fault, *request.argv[3:])}
            )

        try:
            patch.setattr(runtime.workers, "_execution_request", inject)
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "summarize_inference", [PathSource(path=str(source), format="aiperf")], {}
                )
            assert marker.exists()
            assert failure.value.code == (
                "MISSING_OR_CHANGED_INPUT" if stage == "cleanup" else "IO_FAILURE"
            )
            assert source.read_bytes() == revision
            assert not list((runtime.scratch / "artifact-workers").iterdir())
        finally:
            runtime.close()


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.parametrize("has_unprojected_record", [False, True])
@settings(max_examples=4, deadline=None)
@given(padding=st.integers(131_072, 196_608), final_newline=st.booleans())
@example(padding=131_072, final_newline=False)
def test_aiperf_stops_applying_line_limit_after_filling_projection(
    has_unprojected_record: bool, padding: int, final_newline: bool
) -> None:
    pytest.importorskip("aiperf")
    tail = b" " * padding
    if has_unprojected_record:
        tail += b"unparsed"
    if final_newline:
        tail += b"\n"
    raw = json.dumps(_native_record()).encode() + b"\n" + tail
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = root / "profile_export.jsonl"
        source.write_bytes(raw)
        request = AIPerfWorkerRequest(
            source=WorkerInputFile(
                path=str(source), sha256=hashlib.sha256(raw).hexdigest(), byte_length=len(raw)
            ),
            max_rows=1,
            max_line_bytes=1024,
            max_projection_bytes=4096,
        )
        harness = IsolatedWorkerHarness(WorkerRuntimeConfig(root, root, root))
        result = harness.run_typed_sync(AIPERF_WORKER, request)
        assert result.row_count == 1
        assert result.truncated is has_unprojected_record

        with pytest.raises(DomainError) as failure:
            harness.run_typed_sync(AIPERF_WORKER, request.model_copy(update={"max_rows": 2}))
        assert failure.value.code is ErrorCode.DECODE_FAILURE
        assert not list((root / "artifact-workers").iterdir())
