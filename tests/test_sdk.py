from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
from flameox.sdk import observe, phase


@pytest.mark.e2e
@pytest.mark.process
def test_capture_analyzes_real_sdk_observations(tmp_path: Path) -> None:
    executable = str(Path(sys.executable).with_name("flameox"))
    environment = {**os.environ, "FLAMEOX_DATA_DIR": str(tmp_path / "evidence")}
    script = (
        "from flameox.sdk import observe, phase\n"
        "with phase('compile'):\n"
        "    observe('compiled', duration_ns=12)\n"
        "observe('finished')\n"
    )

    result = subprocess.run(
        [
            executable,
            "capture",
            "--provider",
            "observations",
            "--operation",
            "summarize_failures",
            "--cwd",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            script,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    rows = json.loads(result.stdout)["blocks"][1]["rows"]
    assert [(row["name"], row["phase"]) for row in rows] == [
        ("flameox.phase.start", "compile"),
        ("compiled", "compile"),
        ("flameox.phase.end", "compile"),
        ("finished", None),
    ]
    assert rows[1]["values"] == {"duration_ns": 12}

    # The CLI owns the machine-readable failure on stderr.
    artifact = tmp_path / "invalid.jsonl"
    artifact.write_text('{"name":"event","phase":null,"monotonic_ns":1,"values":{"x":1e999}}\n')
    rejected = subprocess.run(
        [executable, "analyze", "summarize_failures", str(artifact), "--format", "observations"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert rejected.returncode == 1
    assert rejected.stdout == ""
    assert json.loads(rejected.stderr)["code"] == "DECODE_FAILURE"


def _read_observation_values(path: Path) -> list[object]:
    with closing(AnalysisRuntime(evidence_directory=path.parent / "evidence")) as runtime:
        result = runtime.analyze(
            "summarize_failures", [PathSource(path=str(path), format="observations")], {}
        )
        return [row["values"] for row in result["blocks"][1]["rows"]]


@pytest.mark.parametrize(
    "invalid_field",
    [
        {"name": ""},
        {"phase": "p" * 201},
        {"monotonic_ns": True},
        {"values": {"x": float("nan")}},
        {"values": {"x": "\ud800"}},
        {"values": {"\ud800": "x"}},
        {"values": {"x": "x" * (16 * 1024)}},
    ],
    ids=[
        "empty-name",
        "long-phase",
        "bool-timestamp",
        "nan",
        "invalid-text",
        "invalid-key",
        "large-line",
    ],
)
def test_imported_observations_enforce_the_sdk_bounds(
    tmp_path: Path, invalid_field: dict[str, object]
) -> None:
    event = {"name": "event", "phase": None, "monotonic_ns": 1, "values": {}, **invalid_field}
    artifact = tmp_path / "invalid.jsonl"
    artifact.write_text(json.dumps(event) + "\n")
    with pytest.raises(RuntimeFailure) as rejected:
        _read_observation_values(artifact)
    assert rejected.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize("shape", ["array", "object", "nesting"])
@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_observation_writer_and_reader_enforce_collection_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, offset: int
) -> None:
    value: object
    if shape == "array":
        value = list(range(256 + offset))
    elif shape == "object":
        value = {str(i): i for i in range(256 + offset)}
    else:
        # The outer values object is at depth zero; its child is at depth one.
        value = "leaf"
        for _ in range(7 + offset):
            value = [value]
    values = {"sample": value}
    event = {"name": "sample", "phase": None, "monotonic_ns": 1, "values": values}
    native_bytes = (json.dumps(event) + "\n").encode()
    imported = tmp_path / "imported.jsonl"
    imported.write_bytes(native_bytes)
    written = tmp_path / "sdk.jsonl"
    monkeypatch.setenv("FLAMEOX_OBSERVATIONS_PATH", str(written))
    observe("before")
    before = written.read_bytes()

    if offset > 0:
        with pytest.raises(ValueError):
            observe("sample", **values)
        assert written.read_bytes() == before
        with pytest.raises(RuntimeFailure) as rejected:
            _read_observation_values(imported)
        assert rejected.value.code == "DECODE_FAILURE"
    else:
        observe("sample", **values)
        assert [json.loads(line)["values"] for line in written.read_bytes().splitlines()] == [
            {},
            values,
        ]
        assert _read_observation_values(imported) == [values]
    assert imported.read_bytes() == native_bytes


@given(
    st.lists(st.sampled_from(("load", "build", "emit")), max_size=8), st.booleans(), st.booleans()
)
@example(["load", "build"], True, True)
def test_nested_observations_restore_the_enclosing_phase(
    names: list[str], fail_body: bool, fail_close: bool
) -> None:
    with TemporaryDirectory() as directory:
        destination = Path(directory) / "events.jsonl"
        primary = ArithmeticError("workload failed")
        with patch.dict(os.environ, {"FLAMEOX_OBSERVATIONS_PATH": str(destination)}):
            with ExitStack() as workload:
                body_failure = (
                    workload.enter_context(pytest.raises(ArithmeticError)) if fail_body else None
                )
                if not fail_body and fail_close and names:
                    workload.enter_context(pytest.raises(OSError))
                with ExitStack() as phases:
                    for name in names:
                        phases.enter_context(phase(name))
                    observe("inside")
                    if fail_close:
                        os.environ["FLAMEOX_OBSERVATIONS_PATH"] = directory
                    if fail_body:
                        raise primary
            if body_failure is not None:
                assert body_failure.value is primary
            os.environ["FLAMEOX_OBSERVATIONS_PATH"] = str(destination)
            observe("outside")
        events = [json.loads(line) for line in destination.read_bytes().splitlines()]
    if fail_body and fail_close:
        notes = getattr(primary, "__notes__", [])
        assert len(notes) == len(names)
        assert all(
            "phase-end" in note and "Error" in note and directory not in note for note in notes
        )
    assert [(event["name"], event["phase"]) for event in events] == [
        *(("flameox.phase.start", name) for name in names),
        ("inside", names[-1] if names else None),
        *(("flameox.phase.end", name) for name in reversed(names) if not fail_close),
        ("outside", None),
    ]
