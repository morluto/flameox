from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.providers.capture import resolve_capture_artifacts
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    MAX_INPUTS,
    CaptureTarget,
    EvidenceSource,
    RuntimeFailure,
    WorkloadBudget,
)
from flameox.source_files import NativeSource


@given(
    contents=st.lists(st.binary(max_size=64), min_size=1, max_size=8),
    format_name=st.sampled_from(("cpuprofile", "heapprofile")),
)
def test_node_profile_collection_bounds_cover_all_files(
    contents: list[bytes], format_name: str
) -> None:
    provider = "node-cpu-profile" if format_name == "cpuprofile" else "node-heap-profile"
    role = "cpu-profile" if format_name == "cpuprofile" else "heap-profile"
    total = sum(map(len, contents))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        expected = {}
        for index, data in enumerate(contents):
            name = f"profile-{index}.{format_name}"
            (root / name).write_bytes(data)
            expected[f"{role}/{name}"] = (hashlib.sha256(data).hexdigest(), len(data))

        def collect(byte_limit: int, file_limit: int) -> list[NativeSource]:
            return resolve_capture_artifacts(
                root,
                format_name=format_name,
                role=role,
                provider_id=provider,
                max_bytes=byte_limit,
                max_files=file_limit,
            )

        for byte_limit, file_limit in [
            (total, len(contents)),
            (total, len(contents) - 1),
            (max(0, total - 1), len(contents)),
        ]:
            if total > byte_limit or len(contents) > file_limit:
                with pytest.raises(RuntimeFailure) as failure:
                    collect(byte_limit, file_limit)
                assert failure.value.code == "LIMIT_EXCEEDED"
            else:
                sources = collect(byte_limit, file_limit)
                assert len(sources) == len(expected)
                assert {item.role: (item.sha256, item.size_bytes) for item in sources} == expected


@pytest.mark.process
def test_node_timeout_preserves_completed_child_profile(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for native profile capture")
    marker = tmp_path / "child-completed"
    workload = tmp_path / "workload.js"
    workload.write_text(
        "if (process.argv[2] === 'child') {\n"
        "  function childOnlyHotspot() {\n"
        "    const end = Date.now() + 50;\n"
        "    while (Date.now() < end) Math.sqrt(Date.now());\n"
        "  }\n"
        "  childOnlyHotspot();\n"
        "} else {\n"
        "  require('node:child_process').fork(__filename, ['child']).on('exit', code => {\n"
        "    if (code !== 0) throw new Error('child failed');\n"
        f"    require('node:fs').writeFileSync({json.dumps(str(marker))}, 'done');\n"
        "    setInterval(() => {}, 1000);\n"
        "  });\n"
        "}\n"
    )

    async def exercise() -> str:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[node, str(workload)],
                    cwd=str(tmp_path),
                    provider_id="node-cpu-profile",
                    budget=WorkloadBudget(timeout_seconds=2),
                ),
                "rank_cpu_hotspots",
                preserve=True,
            )
            assert marker.read_text() == "done"
            execution = result["capture"]["executions"][0]
            assert execution["status"] == "failed"
            assert execution["failure_code"] == "EXECUTION_TIMEOUT"
            assert result["analysis_failure"] is None
            assert any(row["function"] == "childOnlyHotspot" for row in result["blocks"][1]["rows"])
            return str(result["preserved"]["evidence_id"])
        finally:
            runtime.close()

    evidence_id = anyio.run(exercise)
    reopened = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        inspected = reopened.read_evidence(evidence_id)
        artifacts = inspected["body"]["artifacts"]
        assert artifacts
        assert all("/cpu-profile/CPU." in artifact["role"] for artifact in artifacts)
        assert all(artifact["format"] == "cpuprofile" for artifact in artifacts)
    finally:
        reopened.close()


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(profiles=st.one_of(st.integers(1, 4), st.integers(MAX_INPUTS - 2, MAX_INPUTS + 3)))
@example(profiles=MAX_INPUTS)
@example(profiles=MAX_INPUTS + 1)
def test_node_inspection_handoff_respects_analysis_source_limit(profiles: int) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for native profile capture")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        script = root / "workload.cjs"
        script.write_text(
            "const {Worker} = require('node:worker_threads');\n"
            "(async () => {\n"
            "  for (let i = 1; i < Number(process.argv[2]); ++i) {\n"
            "    await new Promise((resolve, reject) => {\n"
            "      const worker = new Worker('Math.sqrt(4)', {eval: true});\n"
            "      worker.once('error', reject);\n"
            "      worker.once('exit', (code) => code ? reject(Error(String(code))) : resolve());\n"
            "    });\n"
            "  }\n"
            "})().catch((error) => { console.error(error); process.exitCode = 1; });\n"
        )
        store = root / "store"

        async def capture() -> str:
            runtime = AnalysisRuntime(evidence_directory=store)
            try:
                result = await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[node, str(script), str(profiles)],
                        cwd=str(root),
                        provider_id="node-cpu-profile",
                    ),
                    "rank_cpu_hotspots",
                    preserve=True,
                )
                if profiles > MAX_INPUTS:
                    assert result["analysis_failure"]["code"] == "INVALID_INPUT"
                else:
                    assert result["analysis_failure"] is None
                return str(result["preserved"]["evidence_id"])
            finally:
                runtime.close()

        evidence_id = anyio.run(capture)
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            inspection = runtime.read_evidence_agent_projection(evidence_id)
            selectors = [
                item["source"]
                for item in inspection["logical_sources"]
                if item["format"] == "cpuprofile"
            ]
            assert len(selectors) == profiles
            assert (
                len(runtime.read_evidence(evidence_id)["body"]["source_layout"]["analysis_sources"])
                == profiles
            )
            handoff = inspection["analysis_sources"]
            assert handoff == ([] if profiles > MAX_INPUTS else selectors)
            selected = [EvidenceSource.model_validate(item) for item in (handoff or selectors[-1:])]
            assert len(runtime.analyze("rank_cpu_hotspots", selected, {})["inputs"]) == len(
                selected
            )
        finally:
            runtime.close()
