from __future__ import annotations

from pathlib import Path

import pytest

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


@pytest.mark.parametrize(
    ("operation", "format_name"),
    [
        ("preview_artifact", "jsonl"),
        ("rank_cpu_hotspots", "py-spy"),
        ("summarize_benchmarks", "nvbench"),
        ("summarize_inference", "vllm-benchmark"),
        ("summarize_inference", "sglang-benchmark"),
        ("summarize_inference", "mooncake-trace"),
        ("inspect_kernel_validation", "kernel-validation"),
        ("inspect_triton_autotune", "triton"),
        ("inspect_triton_autotune", "triton-cache"),
    ],
)
@pytest.mark.parametrize(
    "native",
    [b"\xff", b'{"x":' + b"9" * 5_000 + b"}", b"[" * 10_000 + b"0" + b"]" * 10_000],
    ids=["invalid-unicode", "integer-conversion-limit", "recursive-json"],
)
def test_native_json_decode_failures_remain_typed(
    tmp_path: Path, operation: str, format_name: str, native: bytes
) -> None:
    artifact = tmp_path / "native.json"
    artifact.write_bytes(native)
    source_path = tmp_path if format_name == "nvbench" else artifact
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [PathSource(path=str(source_path), format=format_name)], {})
        assert failure.value.code == "DECODE_FAILURE"
        assert artifact.read_bytes() == native
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("operation", "format_name", "document", "field", "original", "replacement"),
    [
        (
            "rank_cpu_hotspots",
            "py-spy",
            '{"shared":{"frames":[{"name":"work"}]},"profiles":[{"type":"sampled","unit":"none",'
            '"samples":[[0]],"weights":[1]}]}',
            "name",
            '"work"',
            '"other"',
        ),
        (
            "inspect_performance_candidates",
            "sarif",
            '{"version":"2.1.0","runs":[]}',
            "runs",
            "[]",
            "[]",
        ),
    ],
)
def test_native_rankings_cannot_publish_complete_evidence_from_ambiguous_members(
    tmp_path: Path,
    operation: str,
    format_name: str,
    document: str,
    field: str,
    original: str,
    replacement: str,
) -> None:
    path = tmp_path / "artifact.json"
    source = [PathSource(path=str(path), format=format_name)]
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    arguments = {"source_root": str(tmp_path)} if format_name == "sarif" else {}
    try:
        path.write_text(document)
        assert runtime.analyze(operation, source, arguments)["coverage"]["complete"]
        key = '"' + field + '":'
        path.write_text(document.replace(key + original, key + original + "," + key + replacement))
        if format_name == "sarif":
            partial = runtime.analyze(operation, source, arguments)
            assert not partial["coverage"]["complete"]
            assert any("Duplicate JSON object key" in note for note in partial["limitations"])
        else:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(operation, source, arguments)
            assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()
