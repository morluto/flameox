from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure
from flameox.source_files import NativeSource, sha256_file


@pytest.mark.process
def test_compute_sanitizer_xml_projects_classification_and_addresses(tmp_path: Path) -> None:
    artifact = tmp_path / "sanitizer.xml"
    artifact.write_text(
        """<ComputeSanitizerOutput>
<record>
  <kind>Precise</kind><level>Error</level>
  <what><text>Invalid write: Access is out of bounds</text><space>global</space>
    <size>4</size><accessAddress>0x10000002a</accessAddress></what>
  <where><func>write_values</func><path>kernels/vector_add.cu</path><line>8</line></where>
  <who><threadIdx><x>3</x><y>1</y><z>0</z></threadIdx>
    <blockIdx><x>2</x><y>0</y><z>0</z></blockIdx></who>
</record>
</ComputeSanitizerOutput>"""
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_sanitizer_failures",
            [PathSource(path=str(artifact), format="compute-sanitizer")],
            {},
        )
    finally:
        runtime.close()

    assert result["provider"]["id"] == "compute-sanitizer"
    assert result["blocks"][0]["values"] == {"memory_access": 1}
    assert result["blocks"][1]["rows"] == [
        {
            "kind": "Precise",
            "level": "Error",
            "classification": "memory_access",
            "message": "Invalid write: Access is out of bounds",
            "memory_space": "global",
            "access_address": 4_294_967_338,
            "access_size": 4,
            "error_address": None,
            "direction": None,
            "error": None,
            "function": "write_values",
            "path": "kernels/vector_add.cu",
            "line": 8,
            "pc": None,
            "thread": {"x": 3, "y": 1, "z": 0},
            "block": {"x": 2, "y": 0, "z": 0},
            "frames": [],
        }
    ]


@pytest.mark.process
@pytest.mark.parametrize("frame_count", [1001, 1002])
def test_compute_sanitizer_nested_stack_omission_marks_coverage_incomplete(
    tmp_path: Path, frame_count: int
) -> None:
    artifact = tmp_path / "sanitizer.xml"
    frames = "".join(
        f"<frame><func>frame_{index}</func><line>1</line></frame>" for index in range(frame_count)
    )
    artifact.write_text(
        "<ComputeSanitizerOutput><record><kind>precise</kind><hostStack>"
        + frames
        + "</hostStack></record></ComputeSanitizerOutput>"
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "inspect_sanitizer_failures",
            [PathSource(path=str(artifact), format="compute-sanitizer")],
            {},
        )
        assert len(result["blocks"][1]["rows"]) == 1
        assert len(result["blocks"][1]["rows"][0]["frames"]) == 1001
        assert result["coverage"]["rows_observed"] == 1
        assert result["coverage"]["complete"] is (frame_count == 1001)
    finally:
        runtime.close()


@pytest.mark.process
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(("Race", "Precise", "Api")), max_size=12), st.integers(1, 8))
@example(["Precise", "Race"], 1)
@example(["Race", "Precise"], 2)
@example(["Api"], 2)
@example([], 1)
def test_sanitizer_histogram_counts_records_beyond_the_retained_witnesses(
    kinds: list[str], cap: int
) -> None:
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "report.xml"
        artifact.write_text(
            "<ComputeSanitizerOutput><saveLocation><record><kind>Race</kind></record></saveLocation>"
            + "".join(
                f"<record><kind>{kind}</kind><what><text>{index}</text>"
                "<record><kind>Api</kind></record></what></record>"
                for index, kind in enumerate(kinds)
            )
            + "</ComputeSanitizerOutput>"
        )
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        try:
            digest, size = sha256_file(artifact)
            source = NativeSource(artifact, digest, size, "compute-sanitizer", None, "report")
            result = runtime.structured_workers.analyze(
                "inspect_sanitizer_failures",
                [source],
                {},
                max_rows=cap,
                timeout_seconds=10,
                maximum_rss_bytes=runtime.limits.max_memory_bytes,
                maximum_output_bytes=runtime.limits.max_output_bytes,
            )
        finally:
            runtime.close()
    assert result is not None
    classes = [{"Precise": "memory_access", "Race": "race", "Api": "api_error"}[k] for k in kinds]
    assert result.blocks[0]["values"] == Counter(classes)
    assert [(r["message"], r["classification"]) for r in result.blocks[1]["rows"]] == [
        (str(index), label) for index, label in enumerate(classes[:cap])
    ]
    assert result.rows_observed == len(kinds)
    assert result.complete is (len(kinds) <= cap)


@pytest.mark.process
@given(st.from_regex(r"x-flameox-[a-zA-Z0-9._-]{1,24}", fullmatch=True))
@example("x-unknown")
@settings(max_examples=8, deadline=None)
def test_unknown_xml_encoding_returns_a_native_input_failure(encoding: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "sanitizer.xml"
        artifact.write_bytes(
            f'<?xml version="1.0" encoding="{encoding}"?><ComputeSanitizerOutput/>'.encode("ascii")
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            with pytest.raises(
                RuntimeFailure, match="Compute Sanitizer XML is unsupported or invalid"
            ) as failure:
                runtime.analyze(
                    "inspect_sanitizer_failures",
                    [PathSource(path=str(artifact), format="compute-sanitizer")],
                    {},
                )
            assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()
