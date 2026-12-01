from __future__ import annotations

import base64
import errno
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from typing import Any
from uuid import UUID

import anyio
import psutil
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox import filesystem
from flameox import repository as repository_module
from flameox.atomic import fsync_directory
from flameox.canonical import canonical_bytes
from flameox.filesystem import BoundedFileSystem, rename_exclusive
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    EvidenceSource,
    ExperimentCase,
    ExperimentDesign,
    PathSource,
    RequestLimits,
    RuntimeFailure,
)
from flameox.source_files import NativeSource


@pytest.mark.skipif(os.name != "posix", reason="Renames an admitted directory on POSIX")
@pytest.mark.parametrize("component", ["artifacts", "evidence"])
@pytest.mark.parametrize("point", ["before-binding", "during-rename"])
@settings(max_examples=5, deadline=None)
@given(content=st.binary(max_size=32))
def test_repository_rejects_replaced_publication_parent(
    component: str, point: str, content: bytes
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        source = root / "input.txt"
        source.write_bytes(b"native\n" + content.hex().encode())
        store, displaced = root / "store", root / "displaced"
        replacement: Path | None = None

        def move_parent(parent: Path) -> None:
            nonlocal replacement
            parent.rename(displaced)
            parent.mkdir()
            replacement = parent

        native_rename = filesystem._rename_posix_exclusive

        def replace_parent(stage: Path, destination: Path, **kwargs: Any) -> None:
            if not destination.is_relative_to(store / component) or replacement is not None:
                rename_exclusive(stage, destination, **kwargs)
                return
            if point == "before-binding":
                move_parent(destination.parent)
                rename_exclusive(stage, destination, **kwargs)
                return

            def move_before_syscall(source: Path, target: Path, parent_fd: int | None) -> None:
                move_parent(destination.parent)
                native_rename(source, target, parent_fd)

            with pytest.MonkeyPatch.context() as native:
                native.setattr(filesystem, "_rename_posix_exclusive", move_before_syscall)
                rename_exclusive(stage, destination, **kwargs)

        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            patch.setattr(repository_module, "rename_exclusive", replace_parent)
            with pytest.raises(RuntimeFailure) as failed:
                runtime.preserve_evidence(analysis["analysis_id"])
            assert failed.value.code == "REPOSITORY_IO_FAILURE"
            assert replacement is not None and not list(replacement.iterdir())
            if point == "before-binding":
                assert not list(displaced.iterdir())
            else:
                (installed,) = displaced.iterdir()
                assert (
                    installed / ("payload" if component == "artifacts" else "manifest.json")
                ).is_file()
        finally:
            runtime.close()


@pytest.mark.skipif(os.name != "posix", reason="Swaps a POSIX directory for a symlink")
@pytest.mark.parametrize("component", ["artifacts", "evidence"])
@settings(max_examples=5, deadline=None)
@given(content=st.binary(max_size=32))
def test_repository_publication_never_follows_a_replaced_intermediate_directory(
    component: str, content: bytes
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        source = root / "input.txt"
        source.write_bytes(b"native\n" + content.hex().encode())
        store, outside = root / "store", root / "outside"
        outside.mkdir()
        validate = repository_module.EvidenceRepository._assert_no_symlink_path
        swapped: list[Path] = []

        def replace_after_last_check(repository: Any, path: Path) -> None:
            intermediate = store / component / "sha256"
            if swapped and path.is_relative_to(intermediate):
                return  # The replacement lands after the final path check.
            validate(repository, path)
            if path.is_relative_to(intermediate) and path != intermediate and not swapped:
                if intermediate.exists():
                    intermediate.rename(root / "displaced")
                intermediate.symlink_to(outside, target_is_directory=True)
                swapped.append(path)

        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            patch.setattr(
                repository_module.EvidenceRepository,
                "_assert_no_symlink_path",
                replace_after_last_check,
            )
            with pytest.raises(RuntimeFailure) as failed:
                runtime.preserve_evidence(analysis["analysis_id"])
            assert swapped
            assert failed.value.code == "REPOSITORY_CORRUPTION", failed.value.message
            assert not [entry for entry in outside.rglob("*") if entry.is_file()]
        finally:
            runtime.close()


@pytest.mark.parametrize("component", ["artifacts", "evidence"])
@settings(max_examples=6, deadline=None)
@given(content=st.binary(max_size=64))
def test_repository_keeps_an_occupied_bundle_destination(component: str, content: bytes) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        source = root / "input.txt"
        source.write_bytes(b"native\n" + content.hex().encode())
        store = root / "store"
        occupied: Path | None = None
        original: os.stat_result | None = None

        def create_destination(stage: Path, destination: Path, **kwargs: Any) -> None:
            nonlocal occupied, original
            if destination.is_relative_to(store / component) and occupied is None:
                destination.mkdir()
                occupied, original = destination, destination.stat()
            rename_exclusive(stage, destination, **kwargs)

        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            patch.setattr(repository_module, "rename_exclusive", create_destination)
            with pytest.raises(RuntimeFailure) as failed:
                runtime.preserve_evidence(analysis["analysis_id"])
            assert failed.value.code == "REPOSITORY_CORRUPTION"
            assert occupied is not None and original is not None
            assert os.path.samestat(occupied.stat(), original)
            assert not list(occupied.iterdir())
            occupied.rmdir()
            receipt = runtime.preserve_evidence(analysis["analysis_id"])
            assert runtime.preserve_evidence(analysis["analysis_id"]) == receipt
            manifest = runtime.read_evidence(receipt["evidence_id"])
            assert (
                manifest["body"]["artifacts"][0]["sha256"]
                == hashlib.sha256(source.read_bytes()).hexdigest()
            )
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("component", "remove_input"),
    [("metadata", False), ("artifact", False), ("evidence", False), ("evidence", True)],
    ids=["metadata", "artifact", "evidence", "evidence-without-input"],
)
@settings(max_examples=8, deadline=None)
@given(
    content=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=24),
    error_number=st.sampled_from([errno.EIO, errno.EACCES]),
)
def test_preservation_retries_sync_for_already_visible_components(
    component: str, remove_input: bool, content: str, error_number: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source, store = root / "source.txt", root / "store"
        native = (content + "\n").encode()
        source.write_bytes(native)
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
            analysis_id = analysis["analysis_id"]
            digest = hashlib.sha256(native).hexdigest()
            artifact = store / "artifacts" / "sha256" / digest[:2] / digest
            failed_paths = []

            def unavailable(path: Path, *, missing_ok: bool = True) -> None:
                if (
                    (component == "metadata" and path == store)
                    or (component == "artifact" and path == artifact.parent)
                    or (component == "evidence" and path.parent == store / "evidence" / "sha256")
                ):
                    failed_paths.append(path)
                    raise OSError(error_number, "directory sync unavailable", str(path))
                fsync_directory(path, missing_ok=missing_ok)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(repository_module, "fsync_directory", unavailable)
                for attempt in range(2):
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.preserve_evidence(analysis_id)
                    assert failure.value.code == "REPOSITORY_IO_FAILURE"
                    assert (store / "repository.json").is_file()
                    if component in {"artifact", "evidence"}:
                        assert (artifact / "payload").read_bytes() == native
                    if component == "evidence":
                        (manifest_path,) = failed_paths[0].glob("*/manifest.json")
                        if remove_input and attempt == 0:
                            source.unlink()
                            data = manifest_path.parent / "data" / "analysis.json"
                            derived = data.read_bytes()
                            data.write_bytes(b"!" + derived[1:])
                            with pytest.raises(RuntimeFailure) as corrupt:
                                runtime.preserve_evidence(analysis_id)
                            assert corrupt.value.code == "REPOSITORY_CORRUPTION"
                            data.write_bytes(derived)
                assert failed_paths == [failed_paths[0]] * 2

            preserved = runtime.preserve_evidence(analysis_id)
            if component == "evidence":
                assert (failed_paths[0] / preserved["evidence_id"] / "manifest.json").is_file()
        finally:
            runtime.close()

        source.unlink(missing_ok=True)
        reopened = AnalysisRuntime(evidence_directory=store)
        try:
            manifest = reopened.read_evidence(preserved["evidence_id"])
            assert manifest["body"]["artifacts"][0]["sha256"] == digest
            replayed = reopened.analyze(
                "preview_artifact",
                [EvidenceSource(kind="evidence", evidence_id=preserved["evidence_id"])],
                {},
            )
            assert replayed["blocks"][1]["rows"][0]["text"] == content
        finally:
            reopened.close()


@pytest.mark.skipif(os.name != "posix", reason="Uses literal backslash and colon in filenames")
@settings(max_examples=30, deadline=None)
@given(
    stem=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
    template=st.sampled_from(["C:{}", r"reports/{}\sample", "reports/{}.csv", "samples:{}"]),
)
def test_directory_admission_agrees_with_persistable_member_names(stem: str, template: str) -> None:
    relative = template.format(stem)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        directory = root / "input"
        member = directory / relative
        member.parent.mkdir(parents=True)
        member.write_bytes(b"sample")
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            inputs = [PathSource(path=str(directory))]
            if relative.startswith("C:") or "\\" in relative:
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("preview_artifact", inputs, {})
                assert failure.value.code == "INVALID_INPUT"
                assert not store.exists()
            else:
                analysis = runtime.analyze("preview_artifact", inputs, {})
                saved = runtime.preserve_evidence(analysis["analysis_id"])
                manifest = runtime.read_evidence(saved["evidence_id"])
                assert manifest["body"]["source_layout"]["sources"][0]["relative_paths"] == [
                    relative
                ]
        finally:
            runtime.close()


@pytest.mark.skipif(sys.platform != "linux", reason="Uses raw POSIX filenames on Linux")
@settings(max_examples=12, deadline=None)
@given(suffix=st.integers(0x80, 0xFF), nested=st.booleans())
def test_directory_admission_rejects_non_utf8_native_member(suffix: int, nested: bool) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        bundle, store = root / "bundle", root / "store"
        parent = bundle / "nested" if nested else bundle
        parent.mkdir(parents=True)
        # One non-ASCII byte at the end cannot form a complete UTF-8 sequence.
        member = os.fsencode(parent) + b"/samples-" + bytes([suffix])
        with open(member, "wb") as stream:
            stream.write(b"native")
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            with pytest.raises(RuntimeFailure) as error:
                runtime.analyze("preview_artifact", [PathSource(path=str(bundle))], {})
            assert error.value.code == "INVALID_INPUT"
            assert not store.exists()
        finally:
            runtime.close()


def test_missing_repository_metadata_does_not_hide_preserved_evidence(tmp_path: Path) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text('[{"value":1}]')
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        analysis = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        preserved = runtime.preserve_evidence(analysis["analysis_id"])
        (tmp_path / ".flameox" / "repository.json").unlink()

        with pytest.raises(RuntimeFailure) as query_failure:
            runtime.query_evidence()
        assert query_failure.value.code == "REPOSITORY_CORRUPTION"
        with pytest.raises(RuntimeFailure) as read_failure:
            runtime.read_evidence(preserved["evidence_id"])
        assert read_failure.value.code == "REPOSITORY_CORRUPTION"
        second = runtime.analyze(
            "preview_artifact",
            [PathSource(path=str(artifact))],
            {},
            limits=RequestLimits(max_rows=2),
        )
        with pytest.raises(RuntimeFailure) as preserve_failure:
            runtime.preserve_evidence(second["analysis_id"])
        assert preserve_failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@pytest.mark.parametrize("mutation", ["file-to-dir", "dir-to-file", "remove", "add-member"])
def test_source_changed_after_decoding_cannot_return_successful_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    source = tmp_path / "native"
    if mutation in {"dir-to-file", "add-member"}:
        source.mkdir()
        if mutation == "add-member":
            (source / "original").write_bytes(b"")
    else:
        source.write_bytes(b"")
    store = tmp_path / "store"
    runtime = AnalysisRuntime(evidence_directory=store)

    preview_rows = runtime._preview_rows

    @contextmanager
    def replaced(
        admitted: NativeSource, *, text_fragment_chars: int | None
    ) -> Iterator[Iterator[dict[str, Any]]]:
        with preview_rows(admitted, text_fragment_chars=text_fragment_chars) as rows:
            yield rows
        path = admitted.path
        if mutation == "dir-to-file":
            path.rmdir()
            path.write_bytes(b"")
        elif mutation == "file-to-dir":
            path.unlink()
            path.mkdir()
        elif mutation == "remove":
            path.unlink()
        else:
            (path / "new").write_bytes(b"")

    monkeypatch.setattr(runtime, "_preview_rows", replaced)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(source), format="text")],
                {},
                limits=RequestLimits(max_input_files=1),
            )
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        assert not store.exists()
    finally:
        runtime.close()


@pytest.mark.parametrize("growth", [1, 512, 513])
def test_source_revalidation_does_not_read_bytes_beyond_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, growth: int
) -> None:
    first = tmp_path / "first.txt"
    changed = tmp_path / "changed.txt"
    for path in (first, changed):
        path.write_bytes(b"x" * 511 + b"\n")
    grew = False
    revalidated_sizes: list[int] = []
    open_regular = BoundedFileSystem.open_regular
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    preview_rows = runtime._preview_rows

    @contextmanager
    def grows_after_decode(
        admitted: NativeSource, *, text_fragment_chars: int | None
    ) -> Iterator[Iterator[dict[str, Any]]]:
        nonlocal grew
        with preview_rows(admitted, text_fragment_chars=text_fragment_chars) as rows:
            yield rows
        if admitted.path == changed:
            with changed.open("ab") as stream:
                stream.write(b"y" * growth)
            grew = True

    @contextmanager
    def observe_open(fs: BoundedFileSystem, path: Path, **options: Any) -> Iterator[int]:
        with open_regular(fs, path, **options) as descriptor:
            if grew:
                revalidated_sizes.append(os.fstat(descriptor).st_size)
            yield descriptor

    monkeypatch.setattr(runtime, "_preview_rows", grows_after_decode)
    monkeypatch.setattr(BoundedFileSystem, "open_regular", observe_open)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(first)), PathSource(path=str(changed))],
                {},
                limits=RequestLimits(max_input_bytes=1_024),
            )
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        assert all(size <= 512 for size in revalidated_sizes)
        assert sum(revalidated_sizes) <= 1_024
    finally:
        runtime.close()


def test_directory_preview_rejects_members_added_after_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "bundle"
    source.mkdir()
    (source / "original").write_bytes(b"")
    rows: list[dict[str, Any]] = []

    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    preview_rows = runtime._preview_rows

    @contextmanager
    def grows_before_preview(
        admitted: NativeSource, *, text_fragment_chars: int | None
    ) -> Iterator[Iterator[dict[str, Any]]]:
        (admitted.path / "new").write_bytes(b"")
        with preview_rows(admitted, text_fragment_chars=text_fragment_chars) as items:

            def recorded() -> Iterator[dict[str, Any]]:
                for row in items:
                    rows.append(row)
                    yield row

            yield recorded()

    monkeypatch.setattr(runtime, "_preview_rows", grows_before_preview)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(source), format="text")],
                {},
                limits=RequestLimits(max_input_files=1),
            )
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        # Preview emits the admitted inventory; revalidation rejects the extra member.
        assert rows == [{"path": "original", "size_bytes": 0}]
    finally:
        runtime.close()


def test_interrupted_evidence_publication_never_exposes_partial_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text('[{"value":1}]')
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})

    def interrupt_evidence(stage: Path, destination: Path, **kwargs: Any) -> None:
        if "evidence" in destination.parts:
            raise OSError(errno.EIO, "injected evidence publication interruption")
        rename_exclusive(stage, destination, **kwargs)

    monkeypatch.setattr(repository_module, "rename_exclusive", interrupt_evidence)
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.preserve_evidence(result["analysis_id"])
        assert failure.value.code == "REPOSITORY_IO_FAILURE"
        assert runtime.query_evidence()["evidence"] == []
        assert not list((tmp_path / ".flameox" / "evidence").rglob("manifest.json"))
    finally:
        runtime.close()


def test_unpreserved_operations_create_no_durable_state(tmp_path: Path) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
    finally:
        runtime.close()

    assert not (tmp_path / ".flameox").exists()
    assert not (tmp_path / ".diagnostics").exists()
    assert not list(tmp_path.rglob("*.sqlite*"))
    assert not list(tmp_path.rglob("*.duckdb"))


@pytest.mark.parametrize(
    "mutation", ["file_contents", "directory_contents", "directory_member_symlink"]
)
def test_preservation_rejects_input_mutation(tmp_path: Path, mutation: str) -> None:
    artifact = tmp_path / "samples.json"
    source = artifact
    if mutation.startswith("directory"):
        source = tmp_path / "bundle"
        source.mkdir()
        artifact = source / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
        if mutation == "directory_member_symlink":
            target = tmp_path / "replacement.json"
            target.write_bytes(artifact.read_bytes())
            artifact.unlink()
            try:
                artifact.symlink_to(target)
            except (OSError, NotImplementedError):
                pytest.skip("The filesystem does not allow symlinks")
        else:
            artifact.write_text('[{"changed":true}]')
        with pytest.raises(RuntimeFailure) as failure:
            runtime.preserve_evidence(result["analysis_id"])
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        assert not runtime.repository.root.exists()
    finally:
        runtime.close()


@settings(max_examples=12, deadline=None)
@given(admitted=st.integers(0, 4), added=st.integers(1, 4))
def test_directory_growth_is_rejected_before_publication_reads_members(
    admitted: int, added: int
) -> None:
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        bundle, store, rescue = root / "input", root / "store", root / "rescue"
        bundle.mkdir()
        for index in range(admitted):
            (bundle / f"original-{index}").touch()
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            analysis = runtime.analyze(
                "preview_artifact",
                [PathSource(path=str(bundle))],
                {},
                limits=RequestLimits(max_input_files=max(1, admitted)),
            )
            handle = analysis["analysis_id"]
            extras = [bundle / f"extra-{index}" for index in range(added)]
            for path in extras:
                path.touch()

            open_descriptor = BoundedFileSystem.open_descriptor

            def guard_member_reads(filesystem: BoundedFileSystem, path: Path) -> int:
                assert path.parent != bundle.resolve(), "read a member of the changed directory"
                return open_descriptor(filesystem, path)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(BoundedFileSystem, "open_descriptor", guard_member_reads)
                with pytest.raises(RuntimeFailure) as preserve_failure:
                    runtime.preserve_evidence(handle)
                with pytest.raises(RuntimeFailure) as rescue_failure:
                    runtime.rescue_evidence(handle, str(rescue))
            assert (
                preserve_failure.value.code
                == rescue_failure.value.code
                == "MISSING_OR_CHANGED_INPUT"
            )
            assert not store.exists() and not rescue.exists()
            for path in extras:
                path.unlink()
            rescued = runtime.rescue_evidence(handle, str(rescue))
            preserved = runtime.preserve_evidence(handle)
            assert rescued["evidence_id"] == preserved["evidence_id"]
            assert preserved["artifact_count"] == admitted
        finally:
            runtime.close()


@pytest.mark.parametrize(
    ("member", "replacement"),
    [
        ("analysis", "absent"),
        ("shard", "absent"),
        ("bundle", "absent"),
        ("shard", "file"),
        ("bundle", "file"),
        ("shard", "dangling_link"),
        ("bundle", "dangling_link"),
    ],
)
def test_exact_evidence_reads_distinguish_absence_from_corruption(
    tmp_path: Path, member: str, replacement: str
) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        preserved = runtime.preserve_evidence(result["analysis_id"])
        evidence_id = preserved["evidence_id"]
        bundle = tmp_path / ".flameox" / "evidence" / "sha256" / evidence_id[:2] / evidence_id
        selected = {
            "analysis": bundle / "data" / "analysis.json",
            "shard": bundle.parent,
            "bundle": bundle,
        }[member]
        selected.rename(tmp_path / "original")
        if replacement == "file":
            selected.write_text("invalid directory")
        elif replacement == "dangling_link":
            selected.symlink_to(tmp_path / "absent")

        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence(evidence_id)
        assert failure.value.code == (
            "MISSING_EVIDENCE"
            if member != "analysis" and replacement == "absent"
            else "REPOSITORY_CORRUPTION"
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("filename", ["repository.json", "manifest.json", "artifact.json"])
@pytest.mark.parametrize("encoding", ["excessive_depth", "duplicate_member"])
def test_repository_rejects_invalid_json_metadata(
    tmp_path: Path, filename: str, encoding: str
) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    store = tmp_path / "store"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        preserved = runtime.preserve_evidence(result["analysis_id"])
        metadata = next(store.rglob(filename))
        native = (
            b"[" * 10_000 + b"0" + b"]" * 10_000
            if encoding == "excessive_depth"
            else b'{"format_version":"untrusted",' + metadata.read_bytes().lstrip()[1:]
        )
        metadata.write_bytes(native)
        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence(preserved["evidence_id"])
        assert failure.value.code == "REPOSITORY_CORRUPTION"
        assert metadata.read_bytes() == native
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "member", ["root", "prefix", "bundle", "manifest", "data", "artifact", "payload"]
)
def test_repository_rejects_symlinked_evidence_data(tmp_path: Path, member: str) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        preserved = runtime.preserve_evidence(result["analysis_id"])
        evidence_id = preserved["evidence_id"]
        bundle = tmp_path / ".flameox" / "evidence" / "sha256" / evidence_id[:2] / evidence_id
        store = tmp_path / ".flameox"
        artifact_bundle = next((store / "artifacts" / "sha256").glob("*/*"))
        selected = {
            "root": store,
            "prefix": bundle.parent,
            "bundle": bundle,
            "manifest": bundle / "manifest.json",
            "data": bundle / "data",
            "artifact": artifact_bundle,
            "payload": artifact_bundle / "payload",
        }[member]
        outside = tmp_path / "outside-data"
        is_directory = selected.is_dir()
        selected.rename(outside)
        selected.symlink_to(outside, target_is_directory=is_directory)

        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence(evidence_id)

        assert failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "existing",
    [
        (),
        *product(
            (".", "artifacts", "artifacts/sha256"),
            (".", "evidence", "evidence/sha256"),
            (".", ".staging", ".staging/owner"),
        ),
    ],
)
def test_valid_first_use_layout_stays_unmodified_until_preservation(
    tmp_path: Path, existing: tuple[str, ...]
) -> None:
    store = tmp_path / "missing" / "parent" / "store"
    for relative in existing:
        (store / relative).mkdir(parents=True, exist_ok=True)
    artifact = tmp_path / "native.txt"
    artifact.write_text("native evidence")
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        before = sorted(tmp_path.rglob("*"))
        assert runtime.query_evidence()["inventory_status"] == "absent"
        with pytest.raises(RuntimeFailure) as missing:
            runtime.read_evidence("0" * 64)
        assert missing.value.code == "MISSING_EVIDENCE"
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        assert sorted(tmp_path.rglob("*")) == before

        preserved = runtime.preserve_evidence(result["analysis_id"])
        assert (
            runtime.read_evidence(preserved["evidence_id"])["body"]["evidence_kind"] == "analysis"
        )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    "relative",
    [
        ".",
        "artifacts",
        "artifacts/sha256",
        "evidence",
        "evidence/sha256",
        ".staging",
        "artifacts/unrelated",
    ],
)
@pytest.mark.parametrize("kind", ["file", "symlink", "dangling"])
def test_metadata_less_malformed_layout_is_corrupt_for_reads_and_publication(
    tmp_path: Path, relative: str, kind: str
) -> None:
    store = tmp_path / "store"
    selected = store / relative
    selected.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        selected.write_bytes(b"existing contents")
    else:
        outside = tmp_path / "outside"
        if kind == "symlink":
            outside.mkdir()
        selected.symlink_to(outside, target_is_directory=True)
    artifact = tmp_path / "native.txt"
    artifact.write_text("native")
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        before = sorted(tmp_path.rglob("*"))
        actions: tuple[Callable[[], object], ...] = (
            runtime.query_evidence,
            lambda: runtime.read_evidence("0" * 64),
            lambda: runtime.preserve_evidence(result["analysis_id"]),
        )
        for action in actions:
            with pytest.raises(RuntimeFailure) as failure:
                action()
            assert failure.value.code == "REPOSITORY_CORRUPTION"
        assert sorted(tmp_path.rglob("*")) == before
        if kind == "file":
            assert selected.read_bytes() == b"existing contents"
    finally:
        runtime.close()


@pytest.mark.process
def test_concurrent_cleanup_retains_live_staging_and_reclaims_it_after_exit(tmp_path: Path) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        runtime.repository.initialize()
        staging = runtime.repository.root / ".staging"
        existing = set(staging.iterdir())
        with subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
        ) as child:
            owner = staging / f"{child.pid}-session"
            owner.mkdir()
            for i in range(32):
                (owner / str(i)).write_bytes(b"native")
            runtime.repository.cleanup_abandoned_staging()
            assert child.poll() is None
            assert len(list(owner.iterdir())) == 32
            child.communicate(timeout=10)

        # Stop the cleaner at the filesystem deletion boundary. Its real rename
        # must leave a recoverable claim, even if the cleaner never returns.
        crash = """
import os, shutil, sys
from pathlib import Path
from flameox.runtime import AnalysisRuntime
root = Path(sys.argv[1])
remove = shutil.rmtree
def stop_before_delete(claim):
    shutil.rmtree = remove
    peer = AnalysisRuntime(evidence_directory=root)
    peer.repository.cleanup_abandoned_staging()
    assert (claim / "0").read_bytes() == b"native"
    os._exit(19)
shutil.rmtree = stop_before_delete
AnalysisRuntime(evidence_directory=root).repository.cleanup_abandoned_staging()
"""
        interrupted = subprocess.run(
            [sys.executable, "-c", crash, str(runtime.repository.root)], timeout=15, check=False
        )
        assert interrupted.returncode == 19
        assert not owner.exists()
        (abandoned_claim,) = set(staging.iterdir()) - existing
        assert len(list(abandoned_claim.iterdir())) == 32

        together = Barrier(4)

        def sweep() -> None:
            together.wait(timeout=10)
            runtime.repository.cleanup_abandoned_staging()

        with ThreadPoolExecutor(max_workers=4) as cleaners:
            results = [cleaners.submit(sweep) for _ in range(4)]
            for result in results:
                result.result()
        assert not owner.exists()
        assert set(staging.iterdir()) == existing
    finally:
        runtime.close()


@settings(max_examples=6, deadline=None)
@given(claim_id=st.uuids(), native=st.binary(max_size=32))
def test_cleanup_preserves_an_occupied_claim(claim_id: UUID, native: bytes) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        runtime = AnalysisRuntime(evidence_directory=Path(folder) / "store")
        try:
            runtime.repository.initialize()
            staging = runtime.repository.root / ".staging"
            owner = staging / "2147483647-abandoned"
            owner.mkdir()
            (owner / "payload").write_bytes(native)
            claimed = staging / f"{runtime.session_id}-cleanup-{claim_id.hex}"
            claimed.mkdir()
            identity = claimed.stat()
            pid_exists = psutil.pid_exists
            patch.setattr(repository_module, "uuid4", lambda: claim_id)
            patch.setattr(
                psutil,
                "pid_exists",
                lambda pid: pid != 2147483647 and pid_exists(pid),
            )

            runtime.repository.cleanup_abandoned_staging()

            assert os.path.samestat(identity, claimed.stat())
            assert not list(claimed.iterdir())
            assert (owner / "payload").read_bytes() == native
            claimed.rmdir()
            runtime.repository.cleanup_abandoned_staging()
            assert not owner.exists()
        finally:
            runtime.close()


@pytest.mark.parametrize("owner", ["999999999999999999999-owner", "²-owner"])
def test_cleanup_retains_staging_with_unverifiable_process_identity(
    tmp_path: Path, owner: str
) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        runtime.repository.initialize()
        path = runtime.repository.root / ".staging" / owner
        path.mkdir()
        (path / "keep").write_text("unverifiable owner")
        runtime.repository.cleanup_abandoned_staging()
        assert (path / "keep").read_text() == "unverifiable owner"
    finally:
        runtime.close()


def _rehash_bundle(bundle: Path, manifest: dict[str, Any]) -> Path:
    evidence_id = hashlib.sha256(canonical_bytes(manifest["body"])).hexdigest()
    manifest["evidence_id"] = evidence_id
    destination = bundle.parent.parent / evidence_id[:2] / evidence_id
    destination.parent.mkdir(exist_ok=True)
    bundle.rename(destination)
    (destination / "manifest.json").write_bytes(canonical_bytes(manifest))
    return destination


@pytest.mark.process
@pytest.mark.parametrize(
    "recorded_cwd", ["/recording/work", r"C:\recording\work", r"\\server\share\recording"]
)
def test_capture_replay_accepts_working_directories_from_the_recording_host(
    tmp_path: Path, recorded_cwd: str
) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")

    async def capture() -> str:
        result = await runtime.capture_and_analyze(
            CaptureTarget(
                argv=[sys.executable, "-c", "print('done')"],
                cwd=str(tmp_path),
                provider_id="direct",
            ),
            "preview_artifact",
            preserve=True,
        )
        return str(result["preserved"]["evidence_id"])

    try:
        evidence_id = anyio.run(capture)
    finally:
        runtime.close()
    store = tmp_path / "store"
    bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    capture_request = manifest["body"]["capture_request"]
    capture_request["target"]["cwd"] = recorded_cwd
    capture_request["executions"][0]["cwd"] = recorded_cwd
    changed = _rehash_bundle(bundle, manifest)
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        assert (
            runtime.read_evidence(changed.name)["body"]["capture_request"]["target"]["cwd"]
            == recorded_cwd
        )
        refs = runtime.read_evidence_agent_projection(changed.name)["analysis_sources"]
        replay = runtime.analyze(
            "preview_artifact", [EvidenceSource.model_validate(ref) for ref in refs], {}
        )
        assert replay["blocks"][1]["rows"][0]["text"] == "done"
        for record in (capture_request["target"], capture_request["executions"][0]):
            for invalid in ("relative", "C:relative", "/bad\x00name"):
                record["cwd"] = invalid
                changed = _rehash_bundle(changed, manifest)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.read_evidence(changed.name)
                assert failure.value.code == "REPOSITORY_CORRUPTION"
            record["cwd"] = recorded_cwd
    finally:
        runtime.close()


@pytest.mark.process
@settings(max_examples=3, deadline=None)
@given(label=st.text(alphabet="abc -", min_size=1, max_size=8))
def test_persisted_capture_records_bind_each_workload_and_oracle_to_its_design(label: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        argv = [sys.executable, "-c", "print('ok')"]
        override = [*argv, label]
        oracle = [sys.executable, "-c", "pass"]
        design = ExperimentDesign(
            cases=[ExperimentCase(name="default"), ExperimentCase(name="override", argv=override)],
            seed=0,
            blocks=2,
            estimand="mean_difference",
            metric="wall_time_ns",
            practical_threshold=0,
            semantic_oracle=oracle,
        )

        async def capture() -> str:
            result = await runtime.capture_and_analyze(
                CaptureTarget(argv=argv, cwd=str(root), provider_id="direct"),
                "preview_artifact",
                preserve=True,
                experiment=design,
            )
            return str(result["preserved"]["evidence_id"])

        try:
            evidence_id = anyio.run(capture)
        finally:
            runtime.close()
        bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
        original = (bundle / "manifest.json").read_bytes()
        reopened = AnalysisRuntime(evidence_directory=store)
        try:
            valid = reopened.read_evidence(evidence_id)["body"]["capture_request"]["executions"]
            assert {e["case"]: e["argv"] for e in valid} == {"default": argv, "override": override}
            assert all(e["semantic_oracle"]["status"] == "passed" for e in valid)
            manifest_path = bundle / "manifest.json"
            for field, replacement in (
                ("blocks", "1"),
                ("blocks", True),
                ("practical_threshold", "0"),
            ):
                changed = json.loads(original)
                changed["body"]["capture_request"]["experiment"][field] = replacement
                manifest_path.write_bytes(canonical_bytes(changed))
                with pytest.raises(RuntimeFailure) as changed_type:
                    reopened.read_evidence(evidence_id)
                assert changed_type.value.code == "REPOSITORY_CORRUPTION"
            manifest_path.write_bytes(original)
            for change in (
                "default",
                "override",
                "interleave_blocks",
                "drop_oracle",
                "undeclared_oracle",
                "wrong_oracle",
            ):
                manifest = json.loads(original)
                request = manifest["body"]["capture_request"]
                by_case = {e["case"]: e for e in request["executions"]}
                if change in ("default", "override"):
                    by_case[change]["argv"] = override if change == "default" else argv
                elif change == "interleave_blocks":
                    executions = request["executions"]
                    executions[1], executions[2] = executions[2], executions[1]
                elif change == "drop_oracle":
                    by_case["default"]["semantic_oracle"] = None
                elif change == "undeclared_oracle":
                    request["experiment"]["semantic_oracle"] = None
                else:
                    by_case["override"]["semantic_oracle"]["argv"] = argv
                bundle = _rehash_bundle(bundle, manifest)
                with pytest.raises(RuntimeFailure) as failure:
                    reopened.read_evidence(bundle.name)
                assert failure.value.code == "REPOSITORY_CORRUPTION"
        finally:
            reopened.close()


@pytest.mark.parametrize(
    "field, replacement",
    [
        ("inputs", ["not-an-input"]),
        ("input_order", None),
        ("drop_input", None),
        ("sha256", "0" * 64),
        ("size_bytes", None),
        ("role", "different-role"),
        ("format", "text"),
        ("operation", "different-operation"),
        ("artifact_version", "3"),
        ("analysis_path", "retained.json"),
        ("analysis_media_type", "text/plain"),
        ("duplicate_data_path", None),
        ("analysis_failure", {"code": "DECODE_FAILURE", "message": "invalid", "details": {}}),
        ("evidence_kind", "capture"),
        ("evidence_kind", "unknown"),
        ("rows_returned", None),
    ],
)
@given(payloads=st.lists(st.integers(), min_size=2, max_size=4, unique=True))
@settings(max_examples=4, deadline=None)
def test_inventory_rejects_rehashed_manifests_with_inconsistent_fields(
    field: str, replacement: object, payloads: list[int]
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        sources = []
        for index, payload in enumerate(payloads):
            path = root / f"{index}.json"
            path.write_text(json.dumps([str(payload)]))
            sources.append(PathSource(path=str(path)))
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            result = runtime.analyze("preview_artifact", sources, {})
            preserved = runtime.preserve_evidence(result["analysis_id"])
            evidence_id = preserved["evidence_id"]
            bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id
            manifest = json.loads((bundle / "manifest.json").read_text())
            body = manifest["body"]
            if field in body:
                body[field] = replacement
            elif field == "analysis_failure":
                body["analysis_request"]["failure"] = replacement
            elif field == "artifact_version":
                body["artifacts"][0]["format_version"] = replacement
            elif field == "analysis_path":
                data_file = body["data_files"][0]
                (bundle / data_file["path"]).rename(bundle / str(replacement))
                data_file["path"] = replacement
            elif field == "analysis_media_type":
                body["data_files"][0]["media_type"] = replacement
            elif field == "duplicate_data_path":
                body["data_files"].append(body["data_files"][0])
            elif field == "input_order":
                body["inputs"].reverse()
            elif field == "drop_input":
                body["inputs"].pop()
            elif field == "rows_returned":
                body["coverage"][field] = body["coverage"]["rows_observed"] + 1
            elif field == "size_bytes":
                body["inputs"][0][field] += 1
            else:
                body["inputs"][0][field] = replacement
            _rehash_bundle(bundle, manifest)

            with pytest.raises(RuntimeFailure) as failure:
                runtime.query_evidence()

            assert failure.value.code == "REPOSITORY_CORRUPTION"
        finally:
            runtime.close()


def test_repeated_preservation_revalidates_bundle_and_returns_defensive_reference(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        first = runtime.preserve_evidence(result["analysis_id"])
        evidence_id = first["evidence_id"]
        first["evidence_id"] = "0" * 64

        assert runtime.preserve_evidence(result["analysis_id"])["evidence_id"] == evidence_id

        bundle = tmp_path / ".flameox" / "evidence" / "sha256" / evidence_id[:2] / evidence_id
        (bundle / "data" / "analysis.json").write_text("corrupt")
        with pytest.raises(RuntimeFailure) as failure:
            runtime.preserve_evidence(result["analysis_id"])

        assert failure.value.code == "REPOSITORY_CORRUPTION"
    finally:
        runtime.close()


@settings(max_examples=30, deadline=None)
@given(
    st.one_of(st.booleans(), st.floats().filter(lambda n: not n.is_integer()), st.text(), st.none())
)
@example(1.5)
def test_query_rejects_noninteger_limits_before_opening_a_repository(limit: Any) -> None:
    with TemporaryDirectory() as directory:
        store = Path(directory) / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.query_evidence(limit=limit)
            assert failure.value.code == "INVALID_INPUT"
            assert not store.exists()
        finally:
            runtime.close()


@given(
    st.sampled_from(
        [
            "evidence_kind",
            "operation",
            "provider_id",
            "input_sha256",
            "created_after",
            "created_before",
        ]
    ),
    st.one_of(
        st.integers(),
        st.booleans(),
        st.lists(st.text(), max_size=2),
        st.characters(min_codepoint=0xD800, max_codepoint=0xDFFF),
    ),
    st.booleans(),
)
@example("provider_id", "\udcff", False)
@example("provider_id", "\udcff", True)
@settings(max_examples=20, deadline=None)
def test_query_rejects_mistyped_filters_before_inventory_lookup(
    field: str, value: Any, populated: bool
) -> None:
    with TemporaryDirectory() as directory:
        store = Path(directory) / "store"
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            if populated:
                artifact = Path(directory) / "observed.txt"
                artifact.write_text("observed")
                result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
                runtime.preserve_evidence(result["analysis_id"])
            with pytest.raises(RuntimeFailure) as failure:
                runtime.query_evidence(**{field: value})
            assert failure.value.code == "INVALID_INPUT"
            if field == "input_sha256":
                with pytest.raises(RuntimeFailure) as read_failure:
                    runtime.read_evidence(value)
                assert read_failure.value.code == "INVALID_INPUT"
            assert store.exists() is populated
        finally:
            runtime.close()


@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(1, 4), min_size=1, max_size=5), st.integers(3, 7))
def test_query_pages_survive_restart_and_expire_on_publication(
    sizes: list[int], count: int
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        artifact = root / "sample.json"
        ids = []
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            for index in range(count):
                artifact.write_text(str(index))
                result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
                ids.append(runtime.preserve_evidence(result["analysis_id"])["evidence_id"])
            first = runtime.query_evidence(limit=1)
        finally:
            runtime.close()
        cursor = first["continuation"]
        assert cursor is not None
        runtime = AnalysisRuntime(evidence_directory=store)
        try:
            seen = [first["evidence"][0]["evidence_id"]]
            for index in range(count):
                size = sizes[index % len(sizes)]
                page = runtime.query_evidence(limit=size, cursor=cursor)
                assert 1 <= len(page["evidence"]) <= size
                seen.extend(item["evidence_id"] for item in page["evidence"])
                cursor = page["continuation"]
                if cursor is None:
                    break
            assert cursor is None
            assert seen == sorted(ids)
            artifact.write_text(str(count))
            addition = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            runtime.preserve_evidence(addition["analysis_id"])
            with pytest.raises(RuntimeFailure) as stale:
                runtime.query_evidence(cursor=first["continuation"])
            assert stale.value.code == "INVALID_INPUT"
        finally:
            runtime.close()


def test_query_pagination_is_deterministic_and_inventory_bound(tmp_path: Path) -> None:
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        assert runtime.query_evidence()["inventory_status"] == "absent"
        with pytest.raises(RuntimeFailure) as absent_inventory:
            runtime.query_evidence(cursor="invalid-cursor")
        assert absent_inventory.value.code == "INVALID_INPUT"
        assert not (tmp_path / ".flameox").exists()

        for index in range(3):
            artifact = tmp_path / f"samples-{index}.json"
            artifact.write_text(json.dumps([{"value": index}]))
            result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
            runtime.preserve_evidence(result["analysis_id"])

        first = runtime.query_evidence(limit=2)
        recursive_cursor = base64.urlsafe_b64encode(b"[" * 10_000 + b"0" + b"]" * 10_000).decode()
        with pytest.raises(RuntimeFailure) as invalid_cursor:
            runtime.query_evidence(cursor=recursive_cursor)
        assert invalid_cursor.value.code == "INVALID_INPUT"

        decoded_cursor = json.loads(
            base64.urlsafe_b64decode(
                first["continuation"] + "=" * (-len(first["continuation"]) % 4)
            )
        )
        decoded_cursor["offset"] = 100
        beyond_inventory = (
            base64.urlsafe_b64encode(canonical_bytes(decoded_cursor)).decode().rstrip("=")
        )
        with pytest.raises(RuntimeFailure) as invalid_offset:
            runtime.query_evidence(limit=2, cursor=beyond_inventory)
        assert invalid_offset.value.code == "INVALID_INPUT"

        decoded_cursor["offset"] = "1"
        non_integer_offset = base64.urlsafe_b64encode(canonical_bytes(decoded_cursor)).decode()
        with pytest.raises(RuntimeFailure) as invalid_type:
            runtime.query_evidence(limit=2, cursor=non_integer_offset)
        assert invalid_type.value.code == "INVALID_INPUT"

        filtered = runtime.query_evidence(limit=1, operation="preview_artifact")
        with pytest.raises(RuntimeFailure) as changed_filters:
            runtime.query_evidence(
                limit=1,
                operation="rank_cpu_hotspots",
                cursor=filtered["continuation"],
            )
        assert changed_filters.value.code == "INVALID_INPUT"

        with pytest.raises(RuntimeFailure) as malformed_digest:
            runtime.query_evidence(input_sha256="not-a-digest")
        assert malformed_digest.value.code == "INVALID_INPUT"

        first_id = first["evidence"][0]["evidence_id"]
        earliest = runtime.read_evidence(first_id)
        input_digest = earliest["body"]["inputs"][0]["sha256"]
        filtered = runtime.query_evidence(input_sha256=input_digest, limit=1)
        assert [item["evidence_id"] for item in filtered["evidence"]] == [first_id]
        assert filtered["continuation"] is None
    finally:
        runtime.close()


def test_preservation_does_not_mutate_project_git_configuration(tmp_path: Path) -> None:
    git_info = tmp_path / ".git" / "info"
    git_info.mkdir(parents=True)
    exclude = git_info / "exclude"
    exclude.write_text("existing-pattern\n")
    tracked_ignore = tmp_path / ".gitignore"
    tracked_ignore.write_text("tracked-pattern\n")
    artifact = tmp_path / "samples.json"
    artifact.write_text("[]")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        runtime.preserve_evidence(result["analysis_id"])
        runtime.preserve_evidence(result["analysis_id"])
    finally:
        runtime.close()

    assert exclude.read_text().splitlines() == ["existing-pattern"]
    assert tracked_ignore.read_text() == "tracked-pattern\n"


@pytest.mark.parametrize("directory_first", [False, True])
def test_empty_source_kind_is_retained_through_analysis_and_preservation(
    tmp_path: Path, directory_first: bool
) -> None:
    source = tmp_path / "native"
    if directory_first:
        source.mkdir()
    else:
        source.write_bytes(b"")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        inputs = [PathSource(path=str(source), format="text")]
        first = runtime.analyze("preview_artifact", inputs, {})
        assert first["coverage"]["complete"] is True
        preserved = runtime.preserve_evidence(first["analysis_id"])
        manifest = runtime.read_evidence(preserved["evidence_id"])
        assert manifest["body"]["source_layout"]["sources"][0]["is_directory"] is directory_first
        pending = runtime.analyze("preview_artifact", inputs, {}, limits=RequestLimits(max_rows=1))
        if directory_first:
            source.rmdir()
            source.write_bytes(b"")
        else:
            source.unlink()
            source.mkdir()
        # Reusing this path and digest must not reuse the first source's kind.
        second = runtime.analyze("preview_artifact", inputs, {})
        assert second["analysis_id"] != first["analysis_id"]
        with pytest.raises(RuntimeFailure) as failure:
            runtime.preserve_evidence(pending["analysis_id"])
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        assert (
            runtime.preserve_evidence(second["analysis_id"])["evidence_id"]
            != preserved["evidence_id"]
        )
    finally:
        runtime.close()


@pytest.mark.parametrize("document", ["repository", "artifact", "manifest"])
def test_obsolete_repository_formats_are_rejected_without_migration(
    tmp_path: Path, document: str
) -> None:
    source = tmp_path / "native.txt"
    source.write_text("preserved observation\n")
    store = tmp_path / "store"
    runtime = AnalysisRuntime(evidence_directory=store)
    try:
        analysis = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
        reference = runtime.preserve_evidence(analysis["analysis_id"])
        manifest = runtime.read_evidence(reference["evidence_id"])
        assert manifest["format_version"] == "4"
        if document == "repository":
            path = store / "repository.json"
        elif document == "artifact":
            path = next((store / "artifacts").rglob("artifact.json"))
        else:
            path = next((store / "evidence").rglob("manifest.json"))
        payload = json.loads(path.read_bytes())
        payload["format_version"] = "3"
        payload["obsolete_field"] = 10**400 + 1
        path.write_text(json.dumps(payload))
        original = path.read_bytes()
        with pytest.raises(RuntimeFailure) as failure:
            runtime.read_evidence(reference["evidence_id"])
        assert failure.value.code == "UNSUPPORTED_REPOSITORY_FORMAT"
        assert path.read_bytes() == original
    finally:
        runtime.close()


@given(
    actions=st.lists(
        st.sampled_from(("capture", "preserve", "edit", "restart", "query")), max_size=18
    ),
    page_size=st.integers(1, 4),
)
@settings(max_examples=40, deadline=None)
def test_published_inventory_and_session_handles_have_independent_lifetimes(
    actions: list[str], page_size: int
) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        source = root / "native.txt"
        value = 0
        source.write_text(str(value))
        runtime = AnalysisRuntime(evidence_directory=store)
        handle = ""
        live, at_capture = False, -1
        durable: dict[str, str] = {}
        receipt: str | None = None
        try:
            for action in ["capture", "preserve", *actions, "restart", "preserve", "query"]:
                if action == "capture":
                    result = runtime.analyze("preview_artifact", [PathSource(path=str(source))], {})
                    if result["analysis_id"] != handle:
                        receipt = None
                    handle, at_capture, live = result["analysis_id"], value, True
                elif action == "edit":
                    value += 1
                    source.write_text(str(value))
                elif action == "restart":
                    runtime.close()
                    runtime.close()
                    with pytest.raises(RuntimeFailure) as closed:
                        runtime.preserve_evidence(handle)
                    assert closed.value.code == "SESSION_CLOSED"
                    runtime = AnalysisRuntime(evidence_directory=store)
                    live = False
                elif action == "preserve":
                    if not live or (receipt is None and value != at_capture):
                        with pytest.raises(RuntimeFailure) as failure:
                            runtime.preserve_evidence(handle)
                        assert failure.value.code == (
                            "EXPIRED_SESSION_ANALYSIS" if not live else "MISSING_OR_CHANGED_INPUT"
                        )
                    else:
                        published = runtime.preserve_evidence(handle)["evidence_id"]
                        assert receipt is None or receipt == published
                        receipt = published
                        durable[published] = hashlib.sha256(str(at_capture).encode()).hexdigest()
                else:
                    ids: list[str] = []
                    cursor = None
                    while True:
                        page = runtime.query_evidence(limit=page_size, cursor=cursor)
                        ids.extend(item["evidence_id"] for item in page["evidence"])
                        cursor = page["continuation"]
                        if cursor is None:
                            break
                        assert 0 < len(ids) < len(durable)
                    assert ids == sorted(durable)
                    for evidence_id, digest in durable.items():
                        body = runtime.read_evidence(evidence_id)["body"]
                        assert [item["sha256"] for item in body["artifacts"]] == [digest]
        finally:
            runtime.close()


@pytest.mark.skipif(os.name != "posix", reason="Uses native symlink and parent traversal")
@pytest.mark.parametrize("prefix", ["symlink", "missing", "regular-file"])
def test_configured_store_uses_native_parent_traversal_at_first_use(
    tmp_path: Path, prefix: str
) -> None:
    lexical = tmp_path / "lexical"
    lexical.mkdir()
    physical = tmp_path / "physical"
    child = physical / "child"
    child.mkdir(parents=True)
    entry = lexical / "entry"
    if prefix == "symlink":
        entry.symlink_to(child, target_is_directory=True)
    elif prefix == "regular-file":
        entry.write_text("not a directory")
    configured = entry / ".." / "new" / "store"
    expected = physical / "new" / "store"
    artifact = tmp_path / "native.txt"
    artifact.write_text("native bytes\n")
    runtime = AnalysisRuntime(evidence_directory=configured)
    try:
        page = runtime.analyze("preview_artifact", [PathSource(path=str(artifact))], {})
        assert not (physical / "new").exists()
        if prefix != "symlink":
            with pytest.raises(RuntimeFailure) as error:
                runtime.preserve_evidence(page["analysis_id"])
            assert error.value.code == "REPOSITORY_IO_FAILURE"
            assert not (physical / "new").exists()
            assert not (lexical / "new").exists()
            return

        preserved = runtime.preserve_evidence(page["analysis_id"])
        assert (expected / "repository.json").is_file()
        assert not (lexical / "new").exists()
    finally:
        runtime.close()

    artifact.unlink()
    reopened = AnalysisRuntime(evidence_directory=expected)
    try:
        replay = reopened.analyze(
            "preview_artifact",
            [EvidenceSource(kind="evidence", evidence_id=preserved["evidence_id"])],
            {},
        )
        assert replay["blocks"] == page["blocks"]
    finally:
        reopened.close()
