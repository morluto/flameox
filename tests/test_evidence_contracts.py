from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.canonical import canonical_bytes
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.source_files import bundle_digest


def preserve_bundle(root: Path, name: str = "bundle") -> dict[str, Any]:
    bundle = root / name
    bundle.mkdir()
    (bundle / "foo").write_text("x" * 2048)
    runtime = AnalysisRuntime(evidence_directory=root / "store")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
        ref = runtime.preserve_evidence(result["analysis_id"])
        return runtime.read_evidence_agent_projection(ref["evidence_id"])
    finally:
        runtime.close()


@settings(max_examples=8, deadline=None)
@given(values=st.lists(st.integers(-1000, 1000), min_size=1, max_size=8))
@example(values=[1])
def test_live_session_evidence_can_be_rescued_before_corrupt_store_restart(
    values: list[int],
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        artifact = tmp_path / "input.json"
        artifact.write_text(json.dumps([{"value": value} for value in values]))
        configured = tmp_path / "configured-store"
        configured.mkdir()
        (configured / "unexpected").write_text("corrupt")
        rescue = tmp_path / "rescue-store"
        runtime = AnalysisRuntime(evidence_directory=configured)
        try:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            with pytest.raises(RuntimeFailure) as failure:
                runtime.preserve_evidence(result["analysis_id"])
            assert failure.value.code == "REPOSITORY_CORRUPTION"
            assert str(configured) not in str(failure.value.details)

            rescued = runtime.rescue_evidence(result["analysis_id"], str(rescue))
            assert rescued["next_action"]["environment"] == {"FLAMEOX_DATA_DIR": str(rescue)}
            assert (configured / "unexpected").read_text() == "corrupt"
            rescued["next_action"]["environment"]["FLAMEOX_DATA_DIR"] = "mutated"
            rescued = runtime.rescue_evidence(result["analysis_id"], str(rescue))
            assert rescued["next_action"]["environment"] == {"FLAMEOX_DATA_DIR": str(rescue)}
        finally:
            runtime.close()

        artifact.unlink()
        reopened = AnalysisRuntime(evidence_directory=rescue)
        try:
            manifest = reopened.read_evidence(rescued["evidence_id"])
            assert manifest["body"]["operation"] == "preview_artifact"
            projection = reopened.read_evidence_agent_projection(rescued["evidence_id"])
            result = reopened.analyze(
                "preview_artifact",
                [EvidenceSource.model_validate(item) for item in projection["analysis_sources"]],
                {},
            )
            assert [row["value"] for row in result["blocks"][1]["rows"]] == values
        finally:
            reopened.close()


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.parametrize("provider", ["direct", "node-cpu-profile"])
@settings(max_examples=3, deadline=None)
@given(text=st.text(alphabet="ab 123雪", min_size=1, max_size=64))
@example(text="retained evidence")
def test_preserved_capture_can_be_rescued_after_scratch_is_released(
    provider: str, text: str
) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        operation = "preview_artifact" if provider == "direct" else "rank_cpu_hotspots"

        async def capture() -> dict[str, Any]:
            return await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", f"print({text!r})"],
                    cwd=str(tmp_path),
                    provider_id=provider,
                ),
                operation,
            )

        try:
            result = anyio.run(capture)
            reference = runtime.preserve_evidence(result["analysis_id"])
            assert all(not Path(item["path"]).exists() for item in result["inputs"])
            rescued = runtime.rescue_evidence(result["analysis_id"], str(tmp_path / "rescue"))
            assert rescued["evidence_id"] == reference["evidence_id"]
            assert (
                runtime.rescue_evidence(result["analysis_id"], str(tmp_path / "rescue")) == rescued
            )
            assert runtime.preserve_evidence(result["analysis_id"]) == reference
        finally:
            runtime.close()
        reopened = AnalysisRuntime(evidence_directory=tmp_path / "rescue")
        try:
            projection = reopened.read_evidence_agent_projection(rescued["evidence_id"])
            if provider == "direct":
                reanalysis = reopened.analyze(
                    operation,
                    [
                        EvidenceSource.model_validate(item)
                        for item in projection["analysis_sources"]
                    ],
                    {},
                )
                assert reanalysis["blocks"][1]["rows"][0]["text"] == text
            else:
                assert projection["body"]["capture_request"]["executions"][0]["status"] == "failed"
        finally:
            reopened.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "destination_state,prior_replay",
    [
        ("new", "absent"),
        ("new", "live"),
        ("new", "preserved"),
        ("matching", "absent"),
        ("unrelated", "absent"),
        ("missing_parent", "absent"),
        ("missing_parent", "live"),
    ],
)
def test_rescuing_preserved_directory_preserves_scratch_lifetime(
    tmp_path: Path, destination_state: str, prior_replay: str
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "member").write_bytes(b"native")
    store = tmp_path / "store"
    destination = tmp_path / "destination"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        original = runtime.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
        handle = original["analysis_id"]
        evidence_id = runtime.preserve_evidence(handle)["evidence_id"]
        expected_files: set[Path] = set()
        if prior_replay != "absent":
            replay = runtime.analyze(
                "preview_artifact", [EvidenceSource(kind="evidence", evidence_id=evidence_id)], {}
            )
            member = Path(replay["inputs"][0]["path"]) / "member"
            if prior_replay == "live":
                expected_files.add(member)
            else:
                runtime.preserve_evidence(replay["analysis_id"])
                assert not member.exists()

        if destination_state == "matching":
            # A matching store can be verified independently after the original goes offline.
            store.rename(destination)
        elif destination_state == "unrelated":
            alternate = AnalysisRuntime(evidence_directory=destination)
            try:
                other = alternate.analyze(
                    "preview_artifact", [PathSource(path=str(bundle / "member"))], {}
                )
                alternate.preserve_evidence(other["analysis_id"])
            finally:
                alternate.close()
        elif destination_state == "missing_parent":
            destination = tmp_path / "absent" / "destination"

        if destination_state in {"matching", "new"}:
            rescued = runtime.rescue_evidence(handle, str(destination))
            assert rescued["evidence_id"] == evidence_id
            assert rescued["artifact_count"] == 1
        else:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.rescue_evidence(handle, str(destination))
            expected = (
                "MISSING_EVIDENCE" if destination_state == "unrelated" else "REPOSITORY_IO_FAILURE"
            )
            assert failure.value.code == expected
        assert {p for p in runtime.scratch.rglob("*") if p.is_file()} == expected_files
        for path in expected_files:
            assert path.read_bytes() == b"native"
    finally:
        runtime.close()


@pytest.mark.integration
@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_rescue_reports_damaged_preserved_evidence_before_creating_destination(
    tmp_path: Path, damage: str
) -> None:
    artifact = tmp_path / "input.txt"
    artifact.write_text("native contents\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    destination = tmp_path / "rescue"
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        reference = runtime.preserve_evidence(result["analysis_id"])
        source = runtime.repository.select_source(reference["evidence_id"], selector=None)
        payload = source.members[0][1].path
        if damage == "missing":
            payload.unlink()
        else:
            payload.write_text("changed bytes")
        with pytest.raises(RuntimeFailure) as failure:
            runtime.rescue_evidence(result["analysis_id"], str(destination))
        assert failure.value.code == "REPOSITORY_CORRUPTION"
        assert not destination.exists()
    finally:
        runtime.close()


@pytest.mark.integration
def test_rescue_rejects_configured_or_nonempty_destination_without_losing_handle(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "input.json"
    artifact.write_text("[]")
    configured = tmp_path / "store"
    nonempty = tmp_path / "other"
    nonempty.mkdir()
    (nonempty / "file").write_text("owned")
    runtime = AnalysisRuntime(evidence_directory=configured)
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        for destination in (configured, nonempty):
            with pytest.raises(RuntimeFailure) as failure:
                runtime.rescue_evidence(result["analysis_id"], str(destination))
            assert failure.value.code == "INVALID_INPUT"
        assert runtime.preserve_evidence(result["analysis_id"])["evidence_id"]
    finally:
        runtime.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "paths,layout",
    [
        (["a", "b"], "portable"),
        (["A", "a"], "case-sensitive"),
        (["A", "a/b"], "case-sensitive"),
        (["A/x", "a/y"], "case-sensitive"),
        pytest.param(["x" * 1024, "b"], "overlong", id="oversized-component"),
        (["a", "a/b"], "invalid"),
        (["a/b", "a"], "invalid"),
        ([r"\foo", "b"], "invalid"),
        (["C:foo", "b"], "invalid"),
        ([r"a\..\outside", "b"], "invalid"),
    ],
)
def test_manifest_layout_is_contained_and_materializable(
    tmp_path: Path, paths: list[str], layout: str
) -> None:
    projection = preserve_bundle(tmp_path)
    evidence_id = projection["evidence_id"]
    store = tmp_path / "store"
    bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
    manifest = json.loads((bundle / "manifest.json").read_text())
    body = manifest["body"]
    body["artifacts"].append({**body["artifacts"][0], "role": "second"})
    source = body["source_layout"]["sources"][0]
    source["relative_paths"] = paths
    source["artifact_indices"] = [0, 1]
    source["sha256"] = bundle_digest(
        (relative, member["sha256"])
        for relative, member in zip(paths, body["artifacts"], strict=True)
    )
    source["size_bytes"] *= 2
    body["analysis_request"]["inputs"][0]["sha256"] = source["sha256"]
    body["inputs"][0].update(sha256=source["sha256"], size_bytes=source["size_bytes"])
    changed_id = hashlib.sha256(canonical_bytes(body)).hexdigest()
    manifest["evidence_id"] = changed_id
    destination = bundle.parent.parent / changed_id[:2] / changed_id
    destination.parent.mkdir(exist_ok=True)
    bundle.rename(destination)
    (destination / "manifest.json").write_bytes(canonical_bytes(manifest))
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        if layout != "invalid":
            selected = runtime.read_evidence_agent_projection(changed_id)
            sources = [EvidenceSource.model_validate(selected["analysis_sources"][0])]
            probe = runtime.scratch / "CaseProbe"
            probe.touch()
            case_collision = layout == "case-sensitive" and (runtime.scratch / "caseprobe").exists()
            if case_collision or layout == "overlong":
                for _ in range(2):
                    with pytest.raises(RuntimeFailure) as replay:
                        runtime.analyze("preview_artifact", sources, {})
                    assert replay.value.code == "IO_FAILURE"
                    assert str(runtime.scratch) not in replay.value.message
                    assert not any((runtime.scratch / "evidence-sources").iterdir())
            else:
                result = runtime.analyze("preview_artifact", sources, {})
                root = Path(result["inputs"][0]["path"])
                assert sorted(
                    path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
                ) == sorted(paths)
        else:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.read_evidence_agent_projection(changed_id)
            assert failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@pytest.mark.integration
def test_source_selection_checks_selected_payload_not_unrelated_analysis_data(
    tmp_path: Path,
) -> None:
    projection = preserve_bundle(tmp_path)
    evidence_id = projection["evidence_id"]
    store = tmp_path / "store"
    bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
    (bundle / "data" / "analysis.json").write_text("corrupted")
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        result = runtime.analyze(
            "preview_artifact",
            [EvidenceSource.model_validate(projection["analysis_sources"][0])],
            {},
        )
        assert result["blocks"][1]["rows"][0]["path"] == "foo"
        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence_agent_projection(evidence_id)
        assert failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@given(parts=st.lists(st.text(alphabet="abc012", min_size=1, max_size=8), min_size=1, max_size=5))
def test_declared_paths_have_one_spelling_through_publication(parts: list[str]) -> None:
    from pydantic import ValidationError

    from flameox.evidence_models import DataReference
    from flameox.workers.protocol import WorkerOutputFile

    name = "/".join(parts)
    for candidate in (name, f"{name}/", f"{name}//child", f"{name}/./child"):
        artifact = {
            "path": candidate,
            "sha256": "0" * 64,
            "size_bytes": 0,
            "media_type": "text/plain",
        }
        worker = {
            "relative_path": candidate,
            "sha256": "sha256:" + "0" * 64,
            "byte_length": 0,
            "media_type": "text/plain",
            "role": "data",
        }
        if candidate == name:
            assert DataReference.model_validate(artifact).path == name
            assert WorkerOutputFile.model_validate(worker).relative_path == name
        else:
            with pytest.raises(ValidationError):
                DataReference.model_validate(artifact)
            with pytest.raises(ValidationError):
                WorkerOutputFile.model_validate(worker)


@settings(max_examples=8, deadline=None)
@given(suffix=st.text(alphabet="abcdefghij", min_size=1, max_size=6))
def test_directory_sources_preserve_portable_and_legacy_windows_identities(suffix: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "bundle"
        source.mkdir()
        names = [f"Z{suffix}", f"a/{suffix}", f"a-{suffix}"]
        for name in names:
            member = source / name
            member.parent.mkdir(exist_ok=True)
            member.write_text(name)

        def ordered_digest(order: list[str]) -> str:
            return hashlib.sha256(
                b"".join(name.encode() + hashlib.sha256(name.encode()).digest() for name in order)
            ).hexdigest()

        portable = ordered_digest(names)
        legacy = ordered_digest([names[1], names[2], names[0]])
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            generated = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            assert generated["inputs"][0]["sha256"] == portable
            with patch.object(Path, "__lt__", lambda a, b: PureWindowsPath(a) < PureWindowsPath(b)):
                first = runtime.analyze(
                    "preview_artifact",
                    [PathSource(path=str(source), expected_sha256=legacy)],
                    {},
                    limits=RequestLimits(max_rows=1),
                )
            assert first["inputs"][0]["sha256"] == legacy
            reference = runtime.preserve_evidence(first["analysis_id"])
        finally:
            runtime.close()
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            replay = runtime.analyze(
                "preview_artifact",
                [EvidenceSource(kind="evidence", evidence_id=reference["evidence_id"])],
                {},
            )
            assert replay["inputs"][0]["sha256"] == legacy
            assert [row["path"] for row in replay["blocks"][1]["rows"]] == names
            paths = [row["path"] for row in first["blocks"][1]["rows"]]
            token = first["continuation"]
            for _ in names[1:]:
                assert token is not None
                page = runtime.analyze(
                    "preview_artifact",
                    [EvidenceSource(kind="evidence", evidence_id=reference["evidence_id"])],
                    {},
                    limits=RequestLimits(max_rows=1),
                    continuation=token,
                )
                paths.extend(row["path"] for row in page["blocks"][1]["rows"])
                token = page["continuation"]
            assert token is None
            assert paths == names
            saved = runtime.preserve_evidence(replay["analysis_id"])
            assert (
                runtime.read_evidence(saved["evidence_id"])["body"]["inputs"][0]["sha256"] == legacy
            )
        finally:
            runtime.close()
