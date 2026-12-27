from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client

from flameox import runtime as runtime_module
from flameox import source_files
from flameox.atomic import fsync_directory
from flameox.canonical import canonical_bytes
from flameox.filesystem import BoundedFileSystem, rename_exclusive
from flameox.mcp.server import FlameoxServer
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    PathSource,
    PreviewArguments,
    RequestLimits,
    RuntimeFailure,
)


@pytest.mark.parametrize(("shape", "failed_open"), [("file", 2), ("file", 3), ("directory", 2)])
@settings(max_examples=6, deadline=None)
@given(
    payload=st.binary(max_size=32), fault=st.sampled_from((errno.EIO, errno.EACCES, errno.ENOENT))
)
@example(payload=b"rows", fault=errno.ENOENT)
def test_late_authoritative_read_error_preserves_the_replay_handle(
    shape: str, failed_open: int, payload: bytes, fault: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = root / "source"
        if shape == "directory":
            source.mkdir()
            (source / "member").write_bytes(payload)
        else:
            source.write_bytes(payload)
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze(
                "preview_artifact", [PathSource(path=str(source), format="text")], {}
            )
            evidence_id = runtime.preserve_evidence(analysis["analysis_id"])["evidence_id"]
            reference = EvidenceSource(kind="evidence", evidence_id=evidence_id)
            digest = hashlib.sha256(payload).hexdigest()
            authoritative = store / "artifacts" / "sha256" / digest[:2] / digest / "payload"
            native_open = BoundedFileSystem._open_beneath
            opened = 0

            def interrupt_replay(parent: Path, relative: Path) -> int:
                nonlocal opened
                if parent / relative == authoritative:
                    opened += 1
                    if opened == failed_open:
                        raise OSError(fault, "preserved member became unreadable")
                return native_open(parent, relative)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(BoundedFileSystem, "_open_beneath", staticmethod(interrupt_replay))
                with pytest.raises(RuntimeFailure) as error:
                    runtime.analyze("preview_artifact", [reference], {})
            expected = "REPOSITORY_CORRUPTION" if fault == errno.ENOENT else "REPOSITORY_IO_FAILURE"
            assert error.value.code == expected
            if expected == "REPOSITORY_CORRUPTION":
                # Every corruption path keeps the store recovery contract.
                assert (
                    error.value.details["store_identifier"]
                    == hashlib.sha256(str(store).encode()).hexdigest()
                )
                assert error.value.details["configuration_variable"] == "FLAMEOX_DATA_DIR"
                assert len(error.value.details["recovery"]) == 2
            assert str(root) not in error.value.message
            assert authoritative.read_bytes() == payload
            assert not any(runtime.scratch.glob("evidence-sources/*"))
            replay = runtime.analyze("preview_artifact", [reference], {})
            assert replay["blocks"] == analysis["blocks"]
        finally:
            runtime.close()


@settings(max_examples=6, deadline=None)
@given(content=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=16))
def test_rescue_preserves_a_destination_created_before_publication(content: str) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        source, destination = root / "source.txt", root / "rescue"
        source.write_text(content + "\n")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        occupied: os.stat_result | None = None

        def occupy_destination(stage: Path, target: Path) -> None:
            nonlocal occupied
            if target == destination and occupied is None:
                target.mkdir()
                occupied = target.stat()
            rename_exclusive(stage, target)

        try:
            analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            handle = analysis["analysis_id"]
            patch.setattr(runtime_module, "rename_exclusive", occupy_destination)
            with pytest.raises(RuntimeFailure) as failed:
                runtime.rescue_evidence(handle, str(destination))
            assert failed.value.code == "INVALID_INPUT"
            assert occupied is not None and os.path.samestat(occupied, destination.stat())
            assert not list(destination.iterdir())
            destination.rmdir()
            receipt = runtime.rescue_evidence(handle, str(destination))
            assert runtime.rescue_evidence(handle, str(destination)) == receipt
            reopened = AnalysisRuntime(evidence_directory=destination)
            try:
                replay = reopened.analyze(
                    "preview_artifact",
                    [EvidenceSource(kind="evidence", evidence_id=receipt["evidence_id"])],
                    {},
                )
                assert (
                    replay["inputs"][0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
                )
            finally:
                reopened.close()
        finally:
            runtime.close()


@settings(max_examples=6, deadline=None)
@given(payload=st.binary(max_size=32))
def test_evidence_replay_preserves_an_occupied_scratch_directory(payload: bytes) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        bundle, store = root / "bundle", root / "store"
        bundle.mkdir()
        (bundle / "member").write_bytes(payload)
        first = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = first.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
            reference = first.preserve_evidence(analysis["analysis_id"])
        finally:
            first.close()
        shutil.rmtree(bundle)
        runtime = AnalysisRuntime(evidence_directory=store)
        occupied: Path | None = None
        identity: os.stat_result | None = None

        def occupy_destination(stage: Path, target: Path) -> None:
            nonlocal occupied, identity
            if target.is_relative_to(runtime.scratch / "evidence-sources") and occupied is None:
                target.mkdir()
                occupied, identity = target, target.stat()
            rename_exclusive(stage, target)

        try:
            sources = [EvidenceSource(kind="evidence", evidence_id=reference["evidence_id"])]
            patch.setattr(runtime_module, "rename_exclusive", occupy_destination)
            with pytest.raises(RuntimeFailure) as failed:
                runtime.analyze("preview_artifact", sources, {})
            assert failed.value.code == "IO_FAILURE"
            assert occupied is not None and identity is not None
            assert os.path.samestat(identity, occupied.stat())
            assert not list(occupied.iterdir())
            occupied.rmdir()
            replay = runtime.analyze("preview_artifact", sources, {})
            assert replay["inputs"][0]["sha256"] == analysis["inputs"][0]["sha256"]
            assert (occupied / "member").read_bytes() == payload
        finally:
            runtime.close()


@pytest.mark.parametrize("phase", ["parent", "destination"])
@settings(max_examples=6, deadline=None)
@given(
    name=st.text(alphabet="abcdefghij", min_size=1, max_size=12),
    error_number=st.sampled_from([errno.EACCES, errno.EIO]),
)
def test_rescue_reports_path_lookup_outages_without_publication(
    phase: str, name: str, error_number: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        parent = root / "selected"
        parent.mkdir()
        destination = parent / name
        source = root / "rows.txt"
        source.write_text("one\ntwo\n")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            handle = result["analysis_id"]
            target = parent if phase == "parent" else destination
            probe = "stat" if phase == "parent" else "lstat"
            inspect = os.stat if phase == "parent" else os.lstat

            def fail(path: Any, /, *args: Any, **kwargs: Any) -> os.stat_result:
                if isinstance(path, (str, Path)) and Path(path) == target:
                    raise OSError(error_number, "temporary lookup error", str(target))
                return inspect(path, *args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, probe, fail)
                with pytest.raises(RuntimeFailure) as preflight:
                    runtime.preflight_rescue_destination(str(destination))
                assert preflight.value.code == "REPOSITORY_IO_FAILURE"
                assert str(root) not in preflight.value.message
                with pytest.raises(RuntimeFailure) as rescue:
                    runtime.rescue_evidence(handle, str(destination))
                assert rescue.value.code == "REPOSITORY_IO_FAILURE"
                assert str(root) not in rescue.value.message
            assert not list(parent.iterdir())
            assert runtime.preflight_rescue_destination(str(destination)) == str(destination)
            rescued = runtime.rescue_evidence(handle, str(destination))
            assert destination.is_dir()
            assert runtime.rescue_evidence(handle, str(destination)) == rescued
        finally:
            runtime.close()


@settings(max_examples=8, deadline=None)
@given(payload=st.binary(max_size=128))
@pytest.mark.parametrize("restore", [False, True], ids=["changed", "restored"])
def test_directory_preview_projects_the_admitted_inventory(restore: bool, payload: bytes) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "bundle"
        bundle.mkdir()
        member, extra = bundle / "member", bundle / "extra"
        member.write_bytes(payload)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        read_rows = runtime._read_rows
        projected: list[dict[str, Any]] = []

        def preview_during_revision(*args: Any, **kwargs: Any) -> Any:
            member.write_bytes(payload + b"x")
            extra.touch()
            try:
                rows, observed, complete = read_rows(*args, **kwargs)
                projected.extend(rows)
                return rows, observed, complete
            finally:
                if restore:
                    member.write_bytes(payload)
                    extra.unlink()

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime, "_read_rows", preview_during_revision)
                sources = [PathSource(path=str(bundle))]
                limits = RequestLimits(max_input_files=1)
                if not restore:
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze("preview_artifact", sources, {}, limits=limits)
                    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
                else:
                    result = runtime.analyze("preview_artifact", sources, {}, limits=limits)
                    assert projected[0]["input_sha256"] == result["inputs"][0]["sha256"]
            assert [(row["path"], row["size_bytes"]) for row in projected] == [
                (member.name, len(payload))
            ]
        finally:
            runtime.close()


@pytest.mark.integration
@settings(max_examples=10, deadline=None)
@given(
    st.dictionaries(
        st.sampled_from(("private-foo", "private-foo:bar", "private-credentials.json")),
        st.text(alphabet="abc123", max_size=12),
    )
)
@example({})
@example({"private-foo": "one", "private-foo:bar": "two", "private-credentials.json": "one"})
def test_directory_handoff_preserves_empty_bundles_and_exact_members(
    members: dict[str, str],
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "private-bundle"
        bundle.mkdir()
        store = root / "store"
        contents = {name: (text + "\n").encode() for name, text in members.items()}
        for name, payload in contents.items():
            (bundle / name).write_bytes(payload)
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            first = runtime.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
            evidence_id = runtime.preserve_evidence(first["analysis_id"])["evidence_id"]
        finally:
            runtime.close()
        shutil.rmtree(bundle)
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            projection = runtime.read_evidence_agent_projection(evidence_id)
            assert "private-" not in json.dumps(projection)
            (logical,) = projection["analysis_sources"]
            sources = [EvidenceSource.model_validate(logical)]
            if not members:
                sources.append(EvidenceSource(kind="evidence", evidence_id=evidence_id))
            bundle_digest = first["inputs"][0]["sha256"]
            for source in sources:
                replay = runtime.analyze("preview_artifact", [source], {})
                assert replay["inputs"][0]["sha256"] == bundle_digest
                assert replay["blocks"][1]["rows"] == [
                    {"path": name, "size_bytes": len(contents[name]), "input_sha256": bundle_digest}
                    for name in sorted(members)
                ]

            digests = {
                name: hashlib.sha256(payload).hexdigest() for name, payload in contents.items()
            }
            artifacts = projection["body"]["artifacts"]
            assert sorted(item["sha256"] for item in artifacts) == sorted(digests.values())
            selectors = {item["source"]["artifact_selector"] for item in artifacts}
            assert len(selectors) == len(members)
            guessed_roles = {
                hashlib.sha256(f"input:{name}".encode()).hexdigest() for name in members
            }
            assert selectors.isdisjoint(guessed_roles)
            text_by_digest = {digest: members[name] for name, digest in digests.items()}
            for item in artifacts:
                digest = item["sha256"]
                selected = runtime.analyze(
                    "preview_artifact", [EvidenceSource.model_validate(item["source"])], {}
                )
                preserved = runtime.preserve_evidence(selected["analysis_id"])
                (again,) = runtime.read_evidence_agent_projection(preserved["evidence_id"])[
                    "analysis_sources"
                ]
                restored = runtime.analyze(
                    "preview_artifact", [EvidenceSource.model_validate(again)], {}
                )
                for result in (selected, restored):
                    assert result["inputs"][0]["sha256"] == digest
                    assert result["blocks"][1]["rows"] == [
                        {"line": 1, "text": text_by_digest[digest], "input_sha256": digest}
                    ]
        finally:
            runtime.close()


@pytest.mark.parametrize("handoff", ["cold-replay", "warm-replay", "rescue"])
@settings(max_examples=3, deadline=None)
@given(
    payload=st.binary(min_size=1, max_size=64),
    failure_errno=st.sampled_from([errno.EIO, errno.EACCES]),
)
def test_scratch_directory_io_failure_leaves_preserved_evidence_replayable(
    handoff: str, payload: bytes, failure_errno: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        native = root / "native"
        native.mkdir()
        (native / "member").write_bytes(payload)
        store = root / "store"
        rescue = root / "rescue"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            first = runtime.analyze("preview_artifact", [PathSource(path=str(native))], {})
            analysis_id = first["analysis_id"]
            evidence_id = runtime.preserve_evidence(analysis_id)["evidence_id"]
            saved = [EvidenceSource(kind="evidence", evidence_id=evidence_id)]
            shutil.rmtree(native)
            expected_rows = first["blocks"][1]["rows"]
            if handoff == "warm-replay":
                assert runtime.analyze("preview_artifact", saved, {})["blocks"][1]["rows"] == (
                    expected_rows
                )

            filesystem = runtime.scratch / "evidence-sources"
            enumerate_directory = source_files.directory_files
            injected = False

            def unavailable(_path: Path) -> Any:
                nonlocal injected
                injected = True
                raise OSError(failure_errno, "test scratch directory read failed")

            def enumerate_members(path: Path, *, max_files: int | None = None) -> list[Path]:
                if not path.is_relative_to(filesystem):
                    return enumerate_directory(path, max_files=max_files)
                with pytest.MonkeyPatch.context() as filesystem_fault:
                    filesystem_fault.setattr(os, "scandir", unavailable)
                    return enumerate_directory(path, max_files=max_files)

            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(source_files, "directory_files", enumerate_members)
                with pytest.raises(RuntimeFailure) as failure:
                    if handoff == "rescue":
                        runtime.rescue_evidence(analysis_id, str(rescue))
                    else:
                        runtime.analyze("preview_artifact", saved, {})
                assert injected
                assert failure.value.code == "IO_FAILURE"
                assert runtime.read_evidence(evidence_id)["evidence_id"] == evidence_id

            assert not rescue.exists()
            assert not list(filesystem.glob("*.partial-*"))
            if handoff == "rescue":
                receipt = runtime.rescue_evidence(analysis_id, str(rescue))
                assert receipt["evidence_id"] == evidence_id
                restarted = AnalysisRuntime(evidence_directory=rescue)
                try:
                    replay = restarted.analyze("preview_artifact", saved, {})
                finally:
                    restarted.close()
            else:
                replay = runtime.analyze("preview_artifact", saved, {})
            assert replay["blocks"][1]["rows"] == expected_rows
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("provider", ["benchmark-samples", "observations", "torch-profiler"])
def test_self_reporting_capture_retains_workload_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    def workload_available(
        self: AnalysisRuntime,
        provider_id: str,
        target_argv: list[str],
        environment: dict[str, str],
        *,
        cwd: Path,
    ) -> None:
        pass  # The fixture exits without importing optional workload SDKs.

    monkeypatch.setattr(AnalysisRuntime, "_require_workload_python_provider", workload_available)

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", "raise SystemExit(7)"],
                    cwd=str(tmp_path),
                    provider_id=provider,
                    analysis_arguments=(
                        {"start_ns": 1_791_720_000_000_000_000, "end_ns": 1_791_720_000_000_000_100}
                        if provider == "torch-profiler"
                        else {}
                    ),
                ),
                {
                    "benchmark-samples": "summarize_benchmarks",
                    "observations": "summarize_failures",
                    "torch-profiler": "inspect_trace_window",
                }[provider],
                preserve=True,
            )
            execution = result["capture"]["executions"][0]
            assert execution["returncode_scope"] == "workload"
            assert execution["workload_returncode"] == 7
            manifest = runtime.read_evidence(result["preserved"]["evidence_id"])
            assert manifest["body"]["capture_request"]["executions"][0]["workload_returncode"] == 7
            if provider == "torch-profiler":
                assert manifest["body"]["capture_request"]["target"]["analysis_arguments"] == {
                    "start_ns": "1791720000000000000",
                    "end_ns": "1791720000000000100",
                }
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.parametrize(
    "corruption",
    ["role_type", "index_type", "duplicate", "digest", "kind", "analysis_index", "analysis_alias"],
)
@settings(max_examples=5, deadline=None)
@given(native_bytes=st.binary(max_size=64))
def test_source_layout_corruption_is_a_typed_repository_failure(
    corruption: str, native_bytes: bytes
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle = root / "bundle"
        bundle.mkdir()
        (bundle / "member").write_bytes(native_bytes)
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            same_input = PathSource(path=str(bundle))
            result = runtime.analyze("preview_artifact", [same_input, same_input], {})
            ref = runtime.preserve_evidence(result["analysis_id"])
            evidence_id = ref["evidence_id"]
            projection = runtime.read_evidence_agent_projection(evidence_id)
            first, second = projection["analysis_sources"]
            assert first != second
            assert len({item["sha256"] for item in projection["logical_sources"]}) == 1
            path = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
            manifest = json.loads((path / "manifest.json").read_text())
            layout = manifest["body"]["source_layout"]
            match corruption:
                case "role_type":
                    manifest["body"]["artifacts"][0]["role"] = 1
                case "index_type":
                    layout["sources"][0]["artifact_indices"] = [True]
                case "duplicate":
                    layout["sources"][0]["artifact_indices"] = [0, 0]
                case "digest":
                    layout["sources"][0]["sha256"] = "0" * 64
                case "kind":
                    layout["sources"][0]["is_directory"] = False
                case "analysis_index":
                    layout["analysis_sources"][0] = len(layout["sources"])
                case "analysis_alias":
                    layout["analysis_sources"][1] = layout["analysis_sources"][0]
            malformed_id = hashlib.sha256(canonical_bytes(manifest["body"])).hexdigest()
            manifest["evidence_id"] = malformed_id
            destination = path.parent.parent / malformed_id[:2] / malformed_id
            destination.parent.mkdir(exist_ok=True)
            path.rename(destination)
            (destination / "manifest.json").write_bytes(canonical_bytes(manifest))
            with pytest.raises(RuntimeFailure) as failure:
                runtime.read_evidence_agent_projection(malformed_id)
            assert failure.value.code == "REPOSITORY_CORRUPTION"
            assert "recovery" in failure.value.details
        finally:
            runtime.close()


@pytest.mark.integration
def test_artifact_extra_fields_cannot_override_file_identity(tmp_path: Path) -> None:
    artifact = tmp_path / "input.txt"
    artifact.write_text("contents")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        ref = runtime.preserve_evidence(result["analysis_id"])
        evidence_id = ref["evidence_id"]
        path = tmp_path / "store" / "evidence" / "sha256" / evidence_id[:2] / evidence_id
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["body"]["artifacts"][0]["is_directory"] = True
        updated_id = hashlib.sha256(canonical_bytes(manifest["body"])).hexdigest()
        manifest["evidence_id"] = updated_id
        destination = path.parent.parent / updated_id[:2] / updated_id
        destination.parent.mkdir(exist_ok=True)
        path.rename(destination)
        (destination / "manifest.json").write_bytes(canonical_bytes(manifest))
        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence_agent_projection(updated_id)
        assert failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@pytest.mark.integration
def test_preview_offset_is_a_logical_row(tmp_path: Path) -> None:
    assert "row" in PreviewArguments.model_json_schema()["properties"]["offset"]["description"]
    artifact = tmp_path / "lines.txt"
    artifact.write_text("a\nlong second line\nthird\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        result = runtime.analyze(
            "preview_artifact", [PathSource(path=str(artifact))], {"offset": 1}
        )
        assert [row["text"] for row in result["blocks"][1]["rows"]] == ["long second line", "third"]
    finally:
        runtime.close()


@pytest.mark.integration
@settings(max_examples=12, deadline=None)
@given(page_size=st.integers(1, 4), offset=st.integers(0, 3), edit_after_publication=st.booleans())
@example(page_size=1, offset=0, edit_after_publication=True)
def test_mutating_page_handoffs_cannot_change_replay_or_preserved_provenance(
    page_size: int, offset: int, edit_after_publication: bool
) -> None:
    lines = [f"line-{index}" for index in range(12)]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "lines.txt"
        artifact.write_text("\n".join(lines) + "\n")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            first, handoff = runtime.analyze_page(
                "preview_artifact",
                [PathSource(path=str(artifact))],
                {"offset": offset},
                limits=RequestLimits(max_rows=page_size),
            )
            assert handoff is not None
            handoff["limits"]["max_rows"] = page_size + 10
            handoff["options"]["offset"] = offset + 1
            handoff["sources"][0]["path"] = str(root / "absent")
            replay = runtime.next_analysis_request(first)
            assert replay is not None
            assert replay["limits"]["max_rows"] == page_size
            assert replay["options"]["offset"] == offset

            def read_page(
                request: dict[str, Any], source: type[PathSource] | type[EvidenceSource]
            ) -> list[str]:
                second = runtime.analyze(
                    request["operation"],
                    [source.model_validate(item) for item in request["sources"]],
                    request["options"],
                    limits=RequestLimits.model_validate(request["limits"]),
                    continuation=request["continuation"],
                )
                return [row["text"] for row in second["blocks"][1]["rows"]]

            expected = lines[offset + page_size : offset + 2 * page_size]
            assert read_page(replay, PathSource) == expected
            preserved, refreshed = runtime.preserve_evidence_page(first["analysis_id"])
            assert refreshed is not None
            if edit_after_publication:
                refreshed["limits"]["max_rows"] = page_size + 20
                refreshed["options"]["offset"] = offset + 2
                refreshed["sources"][0]["evidence_id"] = "0" * 64
                refreshed["continuation"] = "invalid"
            artifact.unlink()
            manifest = runtime.read_evidence(preserved["evidence_id"])
            request = manifest["body"]["analysis_request"]
            assert request["limits"]["max_rows"] == page_size
            assert request["arguments"]["offset"] == offset
            evidence_id = preserved["evidence_id"]
            bundle = root / "store" / "evidence" / "sha256" / evidence_id[:2] / evidence_id
            (bundle / "data" / "analysis.json").unlink()
            again = runtime.next_analysis_request(first)
            assert again is not None
            assert again["limits"]["max_rows"] == page_size
            assert again["options"]["offset"] == offset
            assert read_page(again, EvidenceSource) == expected
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("inline", [False, True])
@settings(max_examples=5, deadline=None)
@given(
    lines=st.lists(st.text(alphabet=" abλ09", max_size=16), min_size=5, max_size=14),
    page_size=st.integers(1, 4),
)
@example(lines=["one", "two", "three", "four", "five"], page_size=2)
def test_preserved_capture_continuation_uses_discovered_sources(
    inline: bool, lines: list[str], page_size: int
) -> None:
    async def exercise(tmp_path: Path) -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            limits = RequestLimits(max_rows=page_size)
            first = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[
                        sys.executable,
                        "-c",
                        "import sys;print(*sys.argv[1:],sep='\\n')",
                        *lines,
                    ],
                    cwd=str(tmp_path),
                    provider_id="direct",
                ),
                "preview_artifact",
                limits=limits,
                preserve=inline,
            )
            preserved = first.get("preserved") or runtime.preserve_evidence(first["analysis_id"])
            execution = first["capture"]["executions"][0]
            assert execution["returncode_scope"] == "workload"
            assert execution["workload_returncode"] == 0
            projection = runtime.read_evidence_agent_projection(preserved["evidence_id"])
            sources = [
                EvidenceSource.model_validate(item) for item in projection["analysis_sources"]
            ]
            rows = list(first["blocks"][1]["rows"])
            token = first["continuation"]
            for _ in range((len(lines) - 1) // page_size):
                assert token
                page = runtime.analyze(
                    "preview_artifact", sources, {}, limits=limits, continuation=token
                )
                rows.extend(page["blocks"][1]["rows"])
                token = page["continuation"]
            assert token is None
            assert [row["text"] for row in rows] == lines
            assert not list(runtime.scratch.glob("capture-*"))
            artifacts = projection["body"]["artifacts"]
            for artifact in artifacts:
                selected = runtime.analyze(
                    "preview_artifact", [EvidenceSource.model_validate(artifact["source"])], {}
                )
                assert selected["inputs"][0]["sha256"] == artifact["sha256"]
            with pytest.raises(RuntimeFailure, match="Continuation"):
                runtime.analyze(
                    "preview_artifact",
                    sources,
                    {"offset": 1},
                    limits=limits,
                    continuation=first["continuation"],
                )
        finally:
            runtime.close()

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))


@pytest.mark.integration
def test_repository_corruption_has_path_free_recovery(tmp_path: Path) -> None:
    store = tmp_path / "private-store"
    store.mkdir()
    (store / "existing-evidence").write_text("retain")
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.query_evidence()
        assert failure.value.code == "REPOSITORY_CORRUPTION"
        details = failure.value.details
        assert details["configuration_variable"] == "FLAMEOX_DATA_DIR"
        assert "restore" in str(details).lower()
        assert str(store) not in str(details)
        assert (store / "existing-evidence").read_text() == "retain"
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX collector fixture")
@pytest.mark.parametrize("full_output", [False, True])
def test_mcp_collector_failure_retains_profile_and_unknown_workload_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_output: bool,
) -> None:
    collector = tmp_path / "collector"
    collector.write_text(
        f"#!{sys.executable}\n"
        "import json,sys\n"
        "from pathlib import Path\n"
        "document = {'shared': {'frames': [{'name': 'work'}]}, "
        "'profiles': [{'type': 'sampled', 'samples': [[0]], 'weights': [1.0]}]}\n"
        "Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(document))\n"
        "print('collector could not reap child', file=sys.stderr)\n"
        "sys.exit(1)\n"
    )
    collector.chmod(0o755)
    monkeypatch.setattr(
        AnalysisRuntime, "_managed_executable", staticmethod(lambda _: str(collector))
    )

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool(
                "capture_and_rank_cpu_hotspots",
                {
                    "target": {
                        "argv": [sys.executable, "-c", "pass"],
                        "cwd": str(tmp_path),
                        **({"console_output": "full"} if full_output else {}),
                    },
                    "provider": {"kind": "py-spy"},
                    "preserve": True,
                },
            )
            assert result.is_error is False
            partial = result.structured_content
            assert partial["status"] == "partial"
            assert partial["capture"]["outcome"]["failed_count"] == 1
            execution = partial["capture"]["executions"][0]
            assert execution["returncode"] == 1
            assert execution["returncode_scope"] == "collector"
            assert execution["workload_returncode"] is None
            assert partial["capture"]["workload_status"] == "unknown"
            assert "not attributed to the workload" in partial["next_action"]["message"]
            inspected = await client.call_tool(
                "inspect_evidence", {"evidence_id": partial["preserved"]["evidence_id"]}
            )
            assert inspected.is_error is False
            projection = inspected.structured_content
            texts: list[str] = []
            for artifact in projection["body"]["artifacts"]:
                if artifact["format"] == "text":
                    preview = await client.call_tool(
                        "preview_artifact",
                        {"sources": [artifact["source"]]},
                    )
                    texts.extend(
                        row["text"] for row in preview.structured_content["blocks"][1]["rows"]
                    )
            if full_output:
                assert "collector could not reap child" in texts
                assert execution["output_streams"]["stderr_complete"] is True
            else:
                diagnostics = execution["console_diagnostics"]
                assert diagnostics["stderr"] == "collector could not reap child\n"
                assert diagnostics["stderr_omitted_bytes"] == 0
                assert diagnostics["stderr_complete"] is True
                assert texts == []
                assert len(projection["body"]["artifacts"]) == 1
                assert projection["body"]["artifacts"][0]["format"] == "py-spy"
            assert partial["blocks"][1]["rows"]

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.parametrize("content", ["[]", "\n[]", "{}", '\n{"key": 1}', "[", "\n[{]"])
def test_preview_json_empty_object_and_malformed_boundaries(tmp_path: Path, content: str) -> None:
    artifact = tmp_path / "input.json"
    artifact.write_text(content)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if content in {"[", "\n[{]"}:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            assert failure.value.code == "DECODE_FAILURE"
        else:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            assert len(result["blocks"][1]["rows"]) == (1 if "key" in content else 0)
            assert result["coverage"]["complete"]
    finally:
        runtime.close()


@pytest.mark.skipif(os.name != "posix", reason="Uses native POSIX symlink traversal")
@settings(max_examples=8, deadline=None)
@given(depth=st.integers(1, 6))
@example(depth=1)
def test_rescue_publishes_at_the_physical_parent_and_survives_session_cleanup(
    depth: int,
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = root / "rows.txt"
        source.write_text("one\ntwo\n")
        selected = root / "selected"
        nested = selected.joinpath(*(f"level-{index}" for index in range(depth)))
        nested.mkdir(parents=True)
        alias = root / "alias"
        alias.symlink_to(nested, target_is_directory=True)
        destination = alias.joinpath(*(".." for _ in range(depth)), "durable")
        expected = selected / "durable"
        primary = root / "store"
        with closing(AnalysisRuntime(evidence_directory=primary)) as runtime:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            handle = result["analysis_id"]
            assert Path(runtime.preflight_rescue_destination(str(destination))) == expected
            receipt = runtime.rescue_evidence(handle, str(destination))
            assert Path(receipt["next_action"]["environment"]["FLAMEOX_DATA_DIR"]) == expected
            assert expected.is_dir()
            assert not (root / expected.name).exists()
            assert runtime.rescue_evidence(handle, str(expected)) == receipt
            expected.rename(root / "moved")
            assert runtime.rescue_evidence(handle, str(destination)) == receipt
        assert not primary.exists()
        source.unlink()
        with closing(AnalysisRuntime(evidence_directory=expected)) as reopened:
            replayed = reopened.analyze(
                "preview_artifact",
                [EvidenceSource(kind="evidence", evidence_id=receipt["evidence_id"])],
                {},
            )
            assert [row["text"] for row in replayed["blocks"][1]["rows"]] == ["one", "two"]


@settings(max_examples=8, deadline=None)
@given(depth=st.integers(1, 6))
@example(depth=1)
def test_rescue_rejects_untraversable_parents_and_scratch_overlap(depth: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = root / "rows.txt"
        source.write_text("one\n")
        nested = root.joinpath(*(f"level-{index}" for index in range(depth - 1)))
        nested.mkdir(parents=True, exist_ok=True)
        regular_file = nested / "regular-file"
        regular_file.write_bytes(b"present")
        primary = root / "store"
        with closing(AnalysisRuntime(evidence_directory=primary)) as runtime:
            result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            handle = result["analysis_id"]
            unavailable = [regular_file, nested / "missing"]
            parents = unavailable.copy()
            if os.name == "posix":
                loop = nested / "loop"
                loop.symlink_to(loop)
                parents.append(loop)
            for parent in parents:
                destination = str(parent.joinpath(*(".." for _ in range(depth)), "rejected"))
                with pytest.raises(RuntimeFailure) as preflight:
                    runtime.preflight_rescue_destination(destination)
                assert preflight.value.code == "INVALID_INPUT"
                assert str(root) not in preflight.value.message
                if parent in unavailable:
                    with pytest.raises(RuntimeFailure) as rescue:
                        runtime.rescue_evidence(handle, destination)
                    assert rescue.value.code == "REPOSITORY_IO_FAILURE"
            scratch_paths = [runtime.scratch]
            if os.name == "posix":
                alias = root / "scratch-alias"
                alias.symlink_to(runtime.scratch, target_is_directory=True)
                scratch_paths.append(alias)
            for scratch in scratch_paths:
                destination = str(scratch / "rejected")
                with pytest.raises(RuntimeFailure) as preflight:
                    runtime.preflight_rescue_destination(destination)
                assert preflight.value.code == "INVALID_INPUT"
                with pytest.raises(RuntimeFailure) as rescue:
                    runtime.rescue_evidence(handle, destination)
                assert rescue.value.code == "INVALID_INPUT"
            assert not (runtime.scratch / "rejected").exists()
        assert not (root / "rejected").exists()
        assert not primary.exists()


@given(
    numbers=st.lists(st.integers(-(2**192), 2**192), min_size=2, max_size=10),
    page_size=st.integers(1, 4),
    format_name=st.sampled_from(("json", "jsonl")),
)
@settings(max_examples=30, deadline=None)
def test_preserved_pages_reconstruct_exact_native_numbers(
    numbers: list[int], page_size: int, format_name: str
) -> None:

    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / f"rows.{format_name}"
        rows = [{"nested": [value]} for value in numbers]
        artifact.write_text(
            json.dumps(rows) if format_name == "json" else "\n".join(map(json.dumps, rows))
        )
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            page, _ = runtime.analyze_page(
                "preview_artifact",
                [PathSource(path=str(artifact))],
                {},
                limits=RequestLimits(max_rows=page_size),
            )
            handle = page["analysis_id"]
            _, handoff = runtime.preserve_evidence_page(handle)
            values = [row["nested"][0] for row in page["blocks"][1]["rows"]]
        finally:
            runtime.close()
        artifact.unlink()
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            while handoff is not None:
                assert len(values) < len(numbers)
                page, handoff = runtime.analyze_page(
                    handoff["operation"],
                    [EvidenceSource.model_validate(item) for item in handoff["sources"]],
                    handoff["options"],
                    limits=RequestLimits.model_validate(handoff["limits"]),
                    continuation=handoff["continuation"],
                )
                batch = page["blocks"][1]["rows"]
                assert 0 < len(batch) <= page_size
                values.extend(row["nested"][0] for row in batch)
        finally:
            runtime.close()
        assert values == [str(value) if abs(value) >= 2**53 else value for value in numbers]


@pytest.mark.parametrize("evidence_first", [False, True])
@settings(max_examples=4, deadline=None)
@given(lines=st.lists(st.text(alphabet="abc λ", min_size=1, max_size=10), min_size=2, max_size=6))
def test_path_and_evidence_selectors_keep_independent_handoffs(
    lines: list[str], evidence_first: bool
) -> None:
    with (
        TemporaryDirectory() as directory,
        closing(AnalysisRuntime(evidence_directory=Path(directory) / "store")) as runtime,
    ):
        path = Path(directory) / "native.txt"
        path.write_text("\n".join(lines))

        def preserve(producer: str | None) -> EvidenceSource:
            source = PathSource(path=str(path), producer=producer)
            analysis = runtime.analyze("preview_artifact", [source], {})
            ref = runtime.preserve_evidence(analysis["analysis_id"])
            projection = runtime.read_evidence_agent_projection(ref["evidence_id"])
            return EvidenceSource.model_validate(projection["analysis_sources"][0])

        saved, other = preserve(None), preserve("other")
        assert other.evidence_id != saved.evidence_id
        # The bytes are shared, but a selector belongs to exactly one manifest (#325).
        for owner, foreign in ((saved, other), (other, saved)):
            mixed = EvidenceSource(
                kind="evidence",
                evidence_id=owner.evidence_id,
                artifact_selector=foreign.artifact_selector,
            )
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze("preview_artifact", [mixed], {})
            assert failure.value.code == "MISSING_EVIDENCE"
        # Select the same stored file through its explicit path as an independent caller could.
        native = runtime.repository.select_source(
            saved.evidence_id, selector=saved.artifact_selector
        ).members[0][1]
        by_path = PathSource(path=str(native.path), format=native.format, producer=native.producer)
        handoffs = []
        selectors: list[PathSource | EvidenceSource] = (
            [saved, by_path, other] if evidence_first else [by_path, other, saved]
        )
        for source in selectors:
            result = runtime.analyze(
                "preview_artifact", [source], {}, limits=RequestLimits(max_rows=1)
            )
            handoffs.append((result, source))
        for result, selected in handoffs:
            handoff = runtime.next_analysis_request(result)
            assert handoff and len(handoff["sources"]) == 1
            assert handoff["sources"][0]["kind"] == selected.kind
            if isinstance(selected, EvidenceSource):
                assert EvidenceSource.model_validate(handoff["sources"][0]) == selected


@pytest.mark.parametrize("evict_analysis", [False, True])
@settings(max_examples=3, deadline=None)
@given(values=st.lists(st.integers(-20, 20), min_size=2, max_size=6))
def test_rescue_retries_directory_sync_from_the_published_evidence(
    evict_analysis: bool, values: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        native = root / "native.json"
        native.write_text(json.dumps([{"value": value} for value in values]))
        destination = root / "rescue"
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            first = runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(native))],
                {},
                limits=RequestLimits(max_rows=1),
            )
            handle = first["analysis_id"]
            parent_syncs = 0

            def sync_parent(path: Path, *, missing_ok: bool = True) -> None:
                nonlocal parent_syncs
                assert path == root
                assert destination.is_dir()
                parent_syncs += 1
                if parent_syncs <= 2:
                    raise OSError(errno.EIO, "test rescue directory sync failed")
                fsync_directory(path, missing_ok=missing_ok)

            with pytest.MonkeyPatch.context() as fault:
                fault.setattr(runtime_module, "fsync_directory", sync_parent)
                with pytest.raises(RuntimeFailure) as first_failure:
                    runtime.rescue_evidence_page(handle, str(destination))
                assert first_failure.value.code == "REPOSITORY_IO_FAILURE"
                assert destination.is_dir()
                native.unlink()
                if evict_analysis:
                    unrelated = root / "unrelated.txt"
                    for index in range(runtime_module.MAX_SESSION_ANALYSES):
                        unrelated.write_text(str(index))
                        runtime.analyze("preview_artifact", [PathSource(path=str(unrelated))], {})
                    with pytest.raises(RuntimeFailure) as expired:
                        runtime.preserve_evidence(handle)
                    assert expired.value.code == "EXPIRED_SESSION_ANALYSIS"

                with pytest.raises(RuntimeFailure) as second_failure:
                    runtime.rescue_evidence_page(handle, str(destination))
                assert second_failure.value.code == "REPOSITORY_IO_FAILURE"

                receipt, handoff = runtime.rescue_evidence_page(handle, str(destination))
                assert handoff is not None
                assert runtime.rescue_evidence_page(handle, str(destination)) == (receipt, handoff)
                assert parent_syncs == 3
        finally:
            runtime.close()

        reopened = AnalysisRuntime(evidence_directory=destination)
        try:
            assert (
                reopened.read_evidence(receipt["evidence_id"])["evidence_id"]
                == (receipt["evidence_id"])
            )
            replay = reopened.analyze(
                handoff["operation"],
                [EvidenceSource.model_validate(source) for source in handoff["sources"]],
                handoff["options"],
                limits=RequestLimits.model_validate(handoff["limits"]),
                continuation=handoff["continuation"],
            )
            assert replay["blocks"][1]["rows"][0]["value"] == values[1]
        finally:
            reopened.close()


def test_rescue_retry_requires_the_original_publication_episode(tmp_path: Path) -> None:
    from flameox.runtime import MAX_SESSION_ANALYSES

    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        path = tmp_path / "input.txt"
        path.write_text("original")
        source = PathSource(path=str(path))
        handle = runtime.analyze("preview_artifact", [source], {})["analysis_id"]
        destination = tmp_path / "rescue"
        original = runtime.rescue_evidence(handle, str(destination))
        destination.rename(tmp_path / "previous")
        for index in range(MAX_SESSION_ANALYSES):
            path.write_text(str(index))
            runtime.analyze("preview_artifact", [source], {})
        path.write_text("original")
        new_handle = runtime.analyze("preview_artifact", [source], {})["analysis_id"]
        with pytest.raises(RuntimeFailure) as failure:
            runtime.rescue_evidence(handle, str(destination))
        assert failure.value.code == "EXPIRED_SESSION_ANALYSIS"
        assert not destination.exists()
        assert (
            runtime.rescue_evidence(new_handle, str(tmp_path / "new"))["evidence_id"]
            != original["evidence_id"]
        )
    finally:
        runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("plain_first", [False, True])
def test_capture_and_plain_analysis_own_their_evidence(tmp_path: Path, plain_first: bool) -> None:
    store = tmp_path / "store"
    source_path = tmp_path / "captured-path"
    workload = (
        "import os; from pathlib import Path; from flameox.sdk import observe; "
        "Path('captured-path').write_text(os.environ['FLAMEOX_OBSERVATIONS_PATH']); "
        "observe('request.completed', status='ok')"
    )

    async def exercise() -> dict[str, str]:
        runtime = AnalysisRuntime(evidence_directory=store)
        early_plain_ref: str | None = None

        def analyze_native() -> dict[str, Any]:
            return runtime.analyze(
                "summarize_failures",
                [
                    PathSource(
                        path=source_path.read_text(), format="observations", producer="observations"
                    )
                ],
                {},
            )

        async def progress(current: int, total: int, _message: str) -> None:
            nonlocal early_plain_ref
            if plain_first and current == total:
                plain = analyze_native()
                early_plain_ref = runtime.preserve_evidence(plain["analysis_id"])["evidence_id"]

        try:
            capture = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[sys.executable, "-c", workload],
                    cwd=str(tmp_path),
                    provider_id="observations",
                ),
                "summarize_failures",
                progress=progress,
            )
            plain = analyze_native()
            assert plain["analysis_id"] != capture["analysis_id"]
            assert plain["capture"] is None
            assert capture["capture"]["executions"][0]["workload_returncode"] == 0
            assert plain["blocks"] == capture["blocks"]
            capture_ref = runtime.preserve_evidence(capture["analysis_id"])["evidence_id"]
            plain_ref = runtime.preserve_evidence(plain["analysis_id"])["evidence_id"]
            if plain_first:
                assert early_plain_ref == plain_ref
            return {"capture": capture_ref, "analysis": plain_ref}
        finally:
            runtime.close()

    refs = anyio.run(exercise)
    assert refs["analysis"] != refs["capture"]
    replay = AnalysisRuntime(evidence_directory=store)
    try:
        for kind, evidence_id in refs.items():
            projection = replay.read_evidence_agent_projection(evidence_id)
            assert projection["body"]["evidence_kind"] == kind
            assert (projection["body"]["capture_request"] is not None) == (kind == "capture")
            result = replay.analyze(
                "summarize_failures",
                [EvidenceSource.model_validate(item) for item in projection["analysis_sources"]],
                {},
            )
            assert result["capture"] is None
    finally:
        replay.close()


@pytest.mark.parametrize("format_name", ["jsonl", "pytest", "observations"])
@given(
    labels=st.lists(st.text(alphabet="abcδ", min_size=1, max_size=8), min_size=2, max_size=6),
    page_size=st.integers(1, 3),
    eol=st.sampled_from(["\n", "\r\n"]),
)
@settings(max_examples=10, deadline=None)
def test_preserved_event_stream_preview_keeps_native_records_across_pages(
    format_name: str,
    labels: list[str],
    page_size: int,
    eol: str,
) -> None:
    from tempfile import TemporaryDirectory

    records: list[dict[str, object]]
    if format_name != "observations":
        records = [{"event": "test_collected", "nodeid": label} for label in labels]
    else:
        records = [
            {"name": label, "phase": None, "monotonic_ns": index, "values": {"label": label}}
            for index, label in enumerate(labels)
        ]

    with TemporaryDirectory() as directory:
        path = Path(directory) / "events.jsonl"
        separator = eol if format_name == "jsonl" else eol * 2
        path.write_bytes(
            separator.join(
                json.dumps(record, separators=(",\r", ":")) for record in records
            ).encode()
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        store = Path(directory) / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze(
                "preview_artifact" if format_name == "jsonl" else "summarize_failures",
                [PathSource(path=str(path), format=format_name)],
                {},
            )
            evidence_id = runtime.preserve_evidence(analysis["analysis_id"])["evidence_id"]
        finally:
            runtime.close()

        path.unlink()
        reopened = AnalysisRuntime(evidence_directory=store)
        try:
            source = EvidenceSource(kind="evidence", evidence_id=evidence_id)
            rows = []
            token = None
            for _ in records:
                page = reopened.analyze(
                    "preview_artifact",
                    [source],
                    {},
                    limits=RequestLimits(max_rows=page_size),
                    continuation=token,
                )
                rows.extend(page["blocks"][1]["rows"])
                token = page["continuation"]
                if token is None:
                    break
            assert token is None
            assert rows == [{**record, "input_sha256": digest} for record in records]
        finally:
            reopened.close()
