from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import json5
import pytest
import tomlkit
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox import __version__
from flameox.atomic import publication_lock_path
from flameox.providers.environment import SetupFailure
from flameox.setup import (
    SetupClient,
    apply_client_setup,
    default_setup_clients,
    detect_setup_clients,
    parse_setup_clients,
    plan_client_setup,
    read_client_installations,
)


def _sync_was_for_stage(descriptor: int, destination: Path) -> bool:
    identity = os.fstat(descriptor)
    return any(
        os.path.samestat(path.stat(), identity)
        for directory in destination.parent.iterdir()
        if directory.is_dir()
        for path in directory.iterdir()
    )


@pytest.mark.parametrize("stage", ["preferred", "directory"])
@settings(max_examples=5, deadline=None)
@given(tag=st.integers(1, 1_000), fault=st.sampled_from([errno.EIO, errno.EACCES]))
def test_setup_keeps_lookup_errors_distinct_from_an_absent_opencode_config(
    stage: str, tag: int, fault: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as environment:
        root = Path(directory).resolve()
        selected = root / f"config-{tag}"
        selected.mkdir()
        preferred = selected / "opencode.jsonc"
        fallback = selected / "opencode.json"
        preferred.write_text('{ "preferred": true }\n')
        fallback.write_text('{ "older": true }\n')
        environment.setenv("OPENCODE_CONFIG_DIR", str(selected))
        target = preferred if stage == "preferred" else selected

        def interrupt(original: Callable[..., os.stat_result]) -> Callable[..., os.stat_result]:
            def stat(path: object, *args: Any, **kwargs: Any) -> os.stat_result:
                if (
                    isinstance(path, (str, bytes, os.PathLike))
                    and Path(os.fsdecode(path)) == target
                ):
                    raise OSError(fault, "fixture configuration lookup failed", str(target))
                return original(path, *args, **kwargs)

            return stat

        clients = [SetupClient.OPENCODE]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "lstat", interrupt(os.lstat))
            if stage == "preferred":
                patch.setattr(os, "stat", interrupt(os.stat))
            with pytest.raises(SetupFailure, match="Could not inspect OpenCode configuration"):
                plan_client_setup(clients, [], home=root)

        (plan,) = plan_client_setup(clients, [], home=root)
        assert plan.path == preferred
        assert preferred.read_text() == '{ "preferred": true }\n'
        assert fallback.read_text() == '{ "older": true }\n'
        preferred.unlink()
        (plan,) = plan_client_setup(clients, [], home=root)
        assert plan.path == fallback


@pytest.mark.process
@pytest.mark.parametrize("shared_directory", [False, True], ids=["independent", "contended"])
@settings(max_examples=3, deadline=None)
@given(second_operation=st.sampled_from(["setup", "update"]))
def test_configuration_publication_serializes_cooperating_processes(
    shared_directory: bool, second_operation: str
) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        first_home = root / "first"
        second_home = first_home if shared_directory else root / "second"
        for home in {first_home, second_home}:
            apply_client_setup(plan_client_setup([SetupClient.CURSOR], [], home=home))
        first_path = SetupClient.CURSOR.config_path(first_home)
        original = first_path.read_bytes()
        ready = root / "ready"
        release = root / "release"
        publisher = """
import json, os, sys, time
from pathlib import Path
from flameox.providers.environment import SetupFailure
from flameox.setup import (
    SetupClient, apply_client_setup, plan_client_setup, read_client_installations,
)

operation, home, ready, release = sys.argv[1:]
home, ready, release = map(Path, (home, ready, release))
client = SetupClient.CURSOR
if operation == 'paused':
    commit = os.replace
    target = client.config_path(home)
    parent_identity = target.parent.stat()

    def hold_first(source, destination, *args, **kwargs):
        directory = kwargs.get('dst_dir_fd')
        writes_target = (
            Path(destination) == target if directory is None else
            destination == target.name and os.path.samestat(os.fstat(directory), parent_identity)
        )
        if writes_target:
            ready.touch()
            deadline = time.monotonic() + 15
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('publication fixture was never released')
                time.sleep(.01)
        return commit(source, destination, *args, **kwargs)

    os.replace = hold_first
if operation == 'update':
    (installation,) = read_client_installations([client], home=home)
    plans = [installation.plan_update('1.2.3').setup]
else:
    provider = 'memray' if operation == 'paused' else 'py-spy'
    plans = plan_client_setup([client], [provider], home=home)
try:
    (result,) = apply_client_setup(plans)
except SetupFailure as error:
    print(json.dumps({'failure': str(error)}))
else:
    print(json.dumps({'action': result.action}))
"""

        def command(operation: str, home: Path) -> list[str]:
            return [sys.executable, "-c", publisher, operation, str(home), str(ready), str(release)]

        with subprocess.Popen(
            command("paused", first_home), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as first:
            try:
                deadline = time.monotonic() + 8
                while not ready.exists() and first.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert ready.exists(), "the first process did not reach its publication boundary"
                second = subprocess.run(
                    command(second_operation, second_home),
                    capture_output=True,
                    text=True,
                    timeout=8,
                    check=True,
                )
                outcome = json.loads(second.stdout)
                bytes_before_release = first_path.read_bytes()
            finally:
                release.touch()
                try:
                    stdout, stderr = first.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    first.kill()
                    first.communicate()
                    raise

        assert first.returncode == 0, stderr
        assert json.loads(stdout) == {"action": "updated"}
        assert bytes_before_release == original
        if shared_directory:
            assert "Another Flameox command" in outcome["failure"]
            retry = subprocess.run(
                command(second_operation, second_home),
                capture_output=True,
                text=True,
                timeout=8,
                check=True,
            )
            assert json.loads(retry.stdout) == {"action": "updated"}
        else:
            assert outcome == {"action": "updated"}
        remaining = {path.name for path in first_path.parent.iterdir()} - {first_path.name}
        if os.name == "nt":
            assert remaining == {".flameox-publication.lock"}
        else:
            assert remaining == set()


@pytest.mark.parametrize("client", [SetupClient.CURSOR, SetupClient.CODEX])
@settings(max_examples=5, deadline=None)
@given(preference=st.integers(0, 1024))
def test_setup_creation_preserves_a_configuration_published_concurrently(
    client: SetupClient, preference: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.delenv("CODEX_HOME", raising=False)
        (plan,) = plan_client_setup([client], [], home=Path(directory).resolve())
        assert plan.original is None
        competing = (
            f"preference = {preference}\n"
            if client is SetupClient.CODEX
            else json.dumps({"preference": preference})
        ).encode()
        published = False

        def publish(destination: Path) -> None:
            nonlocal published
            if destination == plan.path and not published:
                with destination.open("xb") as stream:
                    stream.write(competing)
                published = True

        def competing_publication(operation: Callable[..., None]) -> Callable[..., None]:
            def attempt(source: str, destination: Path | str, *args: Any, **kwargs: Any) -> None:
                directory = kwargs.get("dst_dir_fd")
                if directory is None:
                    publish(Path(destination))
                elif os.path.samestat(os.fstat(directory), plan.path.parent.stat()):
                    publish(plan.path.parent / destination)
                operation(source, destination, *args, **kwargs)

            return attempt

        for operation in ("replace", "rename", "link"):
            patch.setattr(os, operation, competing_publication(getattr(os, operation)))
        with pytest.raises(SetupFailure, match="configuration changed"):
            apply_client_setup([plan])
        assert published
        assert plan.path.read_bytes() == competing
        assert set(plan.path.parent.iterdir()) <= {
            plan.path,
            publication_lock_path(plan.path.parent),
        }


@pytest.mark.parametrize("client", [SetupClient.CURSOR, SetupClient.CODEX])
@settings(max_examples=5, deadline=None)
@given(preference=st.integers(0, 1024))
def test_setup_rejects_edits_to_an_existing_configuration_during_staging(
    client: SetupClient, preference: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.delenv("CODEX_HOME", raising=False)
        home = Path(directory)
        destination = client.config_path(home)
        destination.parent.mkdir(parents=True)
        original, edit = [
            f"preference = {value}\n"
            if client is SetupClient.CODEX
            else json.dumps({"preference": value})
            for value in (preference, preference + 1)
        ]
        destination.write_text(original)
        (plan,) = plan_client_setup([client], [], home=home)
        assert plan.original == original and plan.action == "create"
        synced = os.fsync
        edited = False

        def edit_after_staging(descriptor: int) -> None:
            nonlocal edited
            synced(descriptor)
            if not edited and _sync_was_for_stage(descriptor, destination):
                destination.write_text(edit)
                edited = True

        patch.setattr(os, "fsync", edit_after_staging)
        with pytest.raises(SetupFailure, match="configuration changed"):
            apply_client_setup([plan])
        assert edited
        assert destination.read_text() == edit
        assert set(destination.parent.iterdir()) <= {
            destination,
            publication_lock_path(destination.parent),
        }


@pytest.mark.skipif(os.name != "posix", reason="The fixture renames an open directory")
@pytest.mark.parametrize("existing", [False, True], ids=["create", "replace"])
@pytest.mark.parametrize("boundary", ["file-sync", "commit"])
@settings(max_examples=5, deadline=None)
@given(preference=st.integers(0, 1024))
def test_publication_keeps_its_stage_in_the_locked_directory(
    existing: bool, boundary: str, preference: int
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        client = SetupClient.CURSOR
        destination = client.config_path(root)
        profile = destination.parent
        displaced = root / "displaced-profile"
        original = json.dumps({"preference": preference}).encode()
        profile.mkdir()
        if existing:
            destination.write_bytes(original)
        (plan,) = plan_client_setup([client], [], home=root)

        def displace_profile() -> None:
            profile.rename(displaced)
            profile.mkdir()
            if existing:
                destination.write_bytes(original)

        if boundary == "file-sync":
            fsync = os.fsync

            def sync_staged_file(descriptor: int) -> None:
                fsync(descriptor)
                if not displaced.exists() and _sync_was_for_stage(descriptor, destination):
                    displace_profile()

            patch.setattr(os, "fsync", sync_staged_file)
            with pytest.raises(SetupFailure, match="configuration location changed"):
                apply_client_setup([plan])
            assert sorted(path.name for path in displaced.iterdir()) == (
                [destination.name] if existing else []
            )
            if existing:
                assert (displaced / destination.name).read_bytes() == original
        else:
            operation = "replace" if existing else "link"
            commit = getattr(os, operation)

            def commit_staged_file(source: str, target: str | Path, **kwargs: Any) -> None:
                directory_fd = kwargs.get("dst_dir_fd")
                expected = destination if directory_fd is None else Path(destination.name)
                if Path(target) == expected:
                    displace_profile()
                commit(source, target, **kwargs)

            patch.setattr(os, operation, commit_staged_file)
            apply_client_setup([plan])
            assert [path.name for path in displaced.iterdir()] == [destination.name]
            assert (displaced / destination.name).read_text() == plan.content
        assert [path.name for path in profile.iterdir()] == ([destination.name] if existing else [])
        if existing:
            assert destination.read_bytes() == original


@pytest.mark.parametrize(
    ("operation", "change"),
    [
        ("setup", "preferred-file"),
        ("update", "preferred-file"),
        ("setup", "profile-alias"),
        ("update", "profile-alias"),
        ("setup", "create-through-alias"),
    ],
)
@settings(max_examples=4, deadline=None)
@given(preference=st.integers(0, 1024))
def test_publication_rechecks_the_active_client_configuration_selection(
    operation: str, change: str, preference: int
) -> None:
    if change != "preferred-file" and os.name == "nt":
        pytest.skip("The directory alias fixture requires POSIX symlinks")
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory).resolve()
        current = root / "current" / "config"
        alternative = root / "alternative" / "config"
        current.mkdir(parents=True)
        alternative.mkdir(parents=True)
        alias = root / "profile"
        if change != "preferred-file":
            alias.symlink_to(current.parent, target_is_directory=True)
        profile = current if change == "preferred-file" else alias / "config"

        client = SetupClient.OPENCODE
        patch.setenv("OPENCODE_CONFIG_DIR", str(profile))
        (template,) = plan_client_setup([client], [], home=root)
        original = json.dumps({**json.loads(template.content), "preference": preference})
        creates_file = change == "create-through-alias"
        selected = current / ("opencode.jsonc" if creates_file else "opencode.json")
        if not creates_file:
            selected.write_text(original)
        if operation == "setup":
            (planned,) = plan_client_setup([client], ["memray"], home=root)
        else:
            (installed,) = read_client_installations([client], home=root)
            planned = installed.plan_update("1.2.3").setup
        assert planned.path == profile / selected.name

        def retarget() -> None:
            alias.unlink()
            alias.symlink_to(alternative.parent, target_is_directory=True)

        if change == "profile-alias":
            inactive = alternative / selected.name
            inactive.write_text(original)
            retarget()
        else:
            inactive = (alternative if creates_file else current) / "opencode.jsonc"
            fsync = os.fsync

            def prefer_new_file(descriptor: int) -> None:
                fsync(descriptor)
                if _sync_was_for_stage(descriptor, selected):
                    if creates_file:
                        retarget()
                    else:
                        inactive.write_text(original)

            patch.setattr(os, "fsync", prefer_new_file)

        with pytest.raises(SetupFailure, match="configuration location changed"):
            apply_client_setup([planned])
        if creates_file:
            assert planned.original is None
            assert not selected.exists() and not inactive.exists()
        else:
            assert selected.read_text() == inactive.read_text() == original
        assert not list(current.glob(".*.tmp"))
        assert not list(alternative.glob(".*.tmp"))


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="FIFOs require POSIX")
@pytest.mark.parametrize("client", ["claude", "codex"])
@pytest.mark.parametrize("operation", ["plan", "apply"])
def test_setup_rejects_special_configuration_files_without_blocking(
    tmp_path: Path, client: str, operation: str
) -> None:
    script = """
import os, sys
from pathlib import Path
from flameox.setup import SetupClient, plan_client_setup, apply_client_setup
from flameox.providers.environment import SetupFailure
root = Path(sys.argv[1])
client = SetupClient(sys.argv[2])
path = client.config_path(root)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text('' if client is SetupClient.CODEX else '{}')
plans = plan_client_setup([client], [], home=root)
path.unlink()
os.mkfifo(path)
try:
    if sys.argv[3] == 'plan':
        plan_client_setup([client], [], home=root)
    else:
        apply_client_setup(plans)
except SetupFailure:
    pass
else:
    raise AssertionError('special configuration accepted')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), client, operation],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == 0, result.stderr


_JSON_LAUNCHER_CLIENTS = [
    client for client in SetupClient if not client.is_toml and client is not SetupClient.OPENCODE
]


@pytest.mark.parametrize("client", _JSON_LAUNCHER_CLIENTS)
def test_json_launcher_lifecycle_preserves_neighbors_and_current_bytes(
    client: SetupClient, tmp_path: Path
) -> None:
    path = client.active_config_path(tmp_path)
    if client is not SetupClient.CLAUDE:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"theme": "dark", client.server_section: {"other": {"command": "other"}}})
        )
    plan = plan_client_setup([client], [], home=tmp_path)[0]
    assert apply_client_setup([plan])[0].action == "created"
    document = json.loads(path.read_bytes())
    entry = document[client.server_section]["flameox"]
    assert entry["command"] == "uvx"
    assert entry["args"][-3:] == ["flameox", "mcp", "serve"]
    assert f"flameox=={__version__}" in entry["args"]
    if client is not SetupClient.CLAUDE:
        assert document["theme"] == "dark"
        assert document[client.server_section]["other"] == {"command": "other"}
    reformatted = json.dumps(document, separators=(",", ":")).encode()
    path.write_bytes(reformatted)
    repeated = plan_client_setup([client], [], home=tmp_path)[0]
    assert apply_client_setup([repeated])[0].action == "already_current"
    assert repeated.content.encode() == path.read_bytes() == reformatted


@settings(max_examples=20, deadline=None)
@given(st.integers(1, 999999), st.integers(-600, 600), st.sampled_from(["\u2028", "\u2029"]))
@example(1, 400, "\u2028")
def test_setup_and_update_preserve_unrelated_json_tokens(
    mantissa: int, exponent: int, separator: str
) -> None:
    with TemporaryDirectory() as directory:
        home = Path(directory)
        path = SetupClient.CURSOR.active_config_path(home)
        path.parent.mkdir(parents=True)
        neighbor = f'"work{separator}scale" : {mantissa}.0000000000000000001e{exponent}'
        previous = json.dumps(
            {"flameox": {"command": f"old{separator}launcher"}}, ensure_ascii=False
        )
        path.write_text("{" + neighbor + ',"mcpServers":' + previous + "}")
        apply_client_setup(plan_client_setup([SetupClient.CURSOR], [], home=home))
        assert neighbor in path.read_text()
        (installation,) = read_client_installations([SetupClient.CURSOR], home=home)
        update = installation.plan_update("9.9.9")
        apply_client_setup([update.setup])
        assert neighbor in path.read_text()
        (updated,) = read_client_installations([SetupClient.CURSOR], home=home)
        assert updated.version == "9.9.9"


@pytest.mark.parametrize("client", [SetupClient.CURSOR, SetupClient.OPENCODE])
@settings(max_examples=8, deadline=None)
@given(key=st.text(alphabet="abc雪", min_size=1, max_size=8))
def test_ambiguous_client_fields_block_setup_and_update(client: SetupClient, key: str) -> None:
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (initial,) = plan_client_setup([client], [], home=home)
        name = json.dumps(key, ensure_ascii=False)
        initial.path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "x"):
            second = f'"\\u{ord(key[0]):04x}{key[1:]}{suffix}"'
            fields = f'"settings":[{{{name}:1,{second}:2}}]'
            source = initial.content.replace("{", "{" + fields + ",", 1)
            initial.path.write_text(source)
            if suffix:
                (plan,) = plan_client_setup([client], [], home=home)
                assert plan.action == "already_current"
                (installed,) = read_client_installations([client], home=home)
                assert fields in installed.plan_update("9.9.9").setup.content
            else:
                with pytest.raises(SetupFailure):
                    plan_client_setup([client], [], home=home)
                with pytest.raises(SetupFailure):
                    read_client_installations([client], home=home)
            assert initial.path.read_text() == source


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
@pytest.mark.parametrize("client", [client for client in SetupClient if not client.is_toml])
def test_nonfinite_literals_follow_the_client_configuration_grammar(
    tmp_path: Path, client: SetupClient, token: str
) -> None:
    (initial,) = plan_client_setup([client], [], home=tmp_path)
    neighbor = f'"settings": [{{"value": {token}, "label": "{token}"}}]'
    source = initial.content.replace("{", "{" + neighbor + ",", 1)
    initial.path.parent.mkdir(parents=True, exist_ok=True)
    initial.path.write_text(source)
    if client.is_jsonc:
        (plan,) = plan_client_setup([client], [], home=tmp_path)
        assert plan.action == "already_current"
        (installed,) = read_client_installations([client], home=tmp_path)
        assert neighbor in installed.plan_update("9.9.9").setup.content
    else:
        with pytest.raises(SetupFailure, match="Could not read"):
            plan_client_setup([client], [], home=tmp_path)
        with pytest.raises(SetupFailure, match="Could not read"):
            read_client_installations([client], home=tmp_path)
    assert initial.path.read_text() == source


@pytest.mark.parametrize("prefix", ["", "\ufeff"])
def test_opencode_setup_edits_active_jsonc_without_losing_comments(
    tmp_path: Path, prefix: str
) -> None:
    config = tmp_path / ".config" / "opencode" / "opencode.jsonc"
    config.parent.mkdir(parents=True)
    config.write_text(
        prefix + '{\n  // keep this comment\n  "theme": "dark",\n'
        '  "enabled": true// keep the scalar comment\n}\n'
    )

    plan = plan_client_setup([SetupClient.OPENCODE], [], home=tmp_path)[0]
    apply_client_setup([plan])

    content = config.read_text()
    document = json5.loads(content)
    assert content.startswith(prefix + "{")
    assert "keep this comment" in content
    assert "true,// keep the scalar comment" in content
    assert document["enabled"] is True
    assert document["theme"] == "dark"
    assert document["mcp"]["flameox"]["type"] == "local"
    assert document["mcp"]["flameox"]["command"][-3:] == ["flameox", "mcp", "serve"]


@pytest.mark.parametrize("extension", ["json", "jsonc"])
def test_opencode_setup_rejects_explicit_null_mcp_sections_consistently(
    tmp_path: Path, extension: str
) -> None:
    config = tmp_path / ".config" / "opencode" / f"opencode.{extension}"
    config.parent.mkdir(parents=True)
    original = '{"theme":"dark","mcp":null}'
    config.write_text(original)
    with pytest.raises(SetupFailure, match="'mcp' must be an object"):
        plan_client_setup([SetupClient.OPENCODE], [], home=tmp_path)
    assert config.read_text() == original


@settings(max_examples=24, deadline=None)
@given(letter=st.characters(min_codepoint=0x10000, max_codepoint=0x10FFFF))
@example(letter="😀")
def test_escaped_environment_matches_the_literal_launcher_environment(letter: str) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for client in (SetupClient.CURSOR, SetupClient.OPENCODE):
            (initial,) = plan_client_setup([client], [], home=root)
            document = json.loads(initial.content)
            environment = {"LOCAL_" + letter: "cache/" + letter}
            field = "environment" if client is SetupClient.OPENCODE else "env"
            document[client.server_section]["flameox"][field] = environment
            initial.path.parent.mkdir(parents=True, exist_ok=True)
            for escaped in (True, False):
                content = json.dumps(document, ensure_ascii=escaped)
                initial.path.write_text(content)
                (planned,) = plan_client_setup([client], [], home=root)
                (installed,) = read_client_installations([client], home=root)
                assert planned.release_environment[1] == installed.environment == environment
                assert initial.path.read_text() == content


@pytest.mark.parametrize("client", [SetupClient.CURSOR, SetupClient.OPENCODE])
@pytest.mark.parametrize(
    "members",
    [r'"BAD": "\ud800"', r'"\udfff": "value"', r'"LOCAL_😀":"a","LOCAL_\ud83d\ude00":"b"'],
)
def test_unlaunchable_or_duplicate_environment_is_rejected_during_planning(
    tmp_path: Path, client: SetupClient, members: str
) -> None:
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    document = json.loads(plan.content)
    field = "environment" if client is SetupClient.OPENCODE else "env"
    document[client.server_section]["flameox"][field] = "PLACEHOLDER"
    source = json.dumps(document).replace('"PLACEHOLDER"', "{" + members + "}")
    plan.path.parent.mkdir(parents=True, exist_ok=True)
    plan.path.write_text(source)
    with pytest.raises(SetupFailure):
        plan_client_setup([client], [], home=tmp_path)
    with pytest.raises(SetupFailure):
        read_client_installations([client], home=tmp_path)
    assert plan.path.read_text() == source


@pytest.mark.parametrize("client", [SetupClient.CODEX, SetupClient.CURSOR])
@settings(max_examples=6, deadline=None)
@given(project=st.text(alphabet="abc雪 123", min_size=1, max_size=12))
def test_project_bound_launchers_migrate_to_the_current_registration(
    client: SetupClient, project: str
) -> None:
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (fresh,) = plan_client_setup([client], [], home=home)
        read = tomlkit.parse if client.is_toml else json.loads
        document = read(fresh.content)
        section = client.server_section
        original = document[section]["flameox"]
        original["command"] = "/opt/uv/bin/uvx"
        original["args"] = [
            "--python",
            "3.12",
            "--from",
            "flameox==0.2.2",
            "flameox",
            "mcp",
            "serve",
            "--project-root",
            f"/work/{project}",
        ]
        original["env"] = {"PROJECT_LABEL": project}
        fresh.path.parent.mkdir(parents=True, exist_ok=True)
        fresh.path.write_text(tomlkit.dumps(document) if client.is_toml else json.dumps(document))
        (update,) = plan_client_setup([client], [], home=home)
        assert update.action == "update"
        apply_client_setup([update])
        migrated = read(fresh.path.read_text())[section]["flameox"]
        assert migrated["command"] == "uvx"
        assert migrated["args"] == read(fresh.content)[section]["flameox"]["args"]
        assert migrated["env"] == {"PROJECT_LABEL": project}
        (again,) = plan_client_setup([client], [], home=home)
        assert again.action == "already_current"


@settings(deadline=None)
@given(comment=st.text(alphabet="abc 123é", min_size=1, max_size=24))
def test_codex_toml_setup_preserves_comments_and_unrelated_settings(comment: str) -> None:
    with TemporaryDirectory() as directory:
        home = Path(directory)
        config = SetupClient.CODEX.config_path(home)
        config.parent.mkdir(parents=True)
        config.write_text('# keep this comment\nmodel = "gpt"\n')
        (initial,) = plan_client_setup([SetupClient.CODEX], [], home=home)
        apply_client_setup([initial])
        document = tomlkit.parse(config.read_text())
        assert document["model"] == "gpt"
        assert document["mcp_servers"]["flameox"]["command"] == "uvx"
        assert "# keep this comment" in config.read_text()

        args = document["mcp_servers"]["flameox"]["args"]
        pin = f"flameox=={__version__}"
        entries = [f'    "{value}",  # {comment}' for value in args]
        original = (
            "# keep this comment\nmodel = 'gpt'\n[mcp_servers.flameox]\ncommand = 'uvx'\n"
            + "args = [\n"
            + "\n".join(entries)
            + "\n]\n"
        )
        config.write_text(original)
        (update,) = plan_client_setup([SetupClient.CODEX], ["memray"], home=home)
        apply_client_setup([update])
        assert config.read_text() == original.replace(
            f'"{pin}"', f'"flameox[memory]=={__version__}"'
        )
        (repeated,) = plan_client_setup([SetupClient.CODEX], ["memray"], home=home)
        assert repeated.action == "already_current"
        assert repeated.content == config.read_text()


@given(
    client=st.sampled_from(list(SetupClient)),
    suffix=st.text(alphabet="abc-_ 09é", max_size=12),
    value=st.text(alphabet="abc =:09é", max_size=20),
    case=st.sampled_from(["valid", "empty_name", "equals_name", "nul_name", "nul_value", "type"]),
)
def test_setup_and_update_admit_only_launchable_client_environment_entries(
    client: SetupClient, suffix: str, value: str, case: str
) -> None:
    name = "LOCAL_" + suffix
    environment = {
        "valid": {name: value},
        "empty_name": {"": value},
        "equals_name": {"LOCAL=" + suffix: value},
        "nul_name": {"LOCAL\x00" + suffix: value},
        "nul_value": {name: value + "\x00"},
        "type": {name: False},
    }[case]
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (initial,) = plan_client_setup([client], [], home=home)
        path = initial.path
        document = tomlkit.parse(initial.content) if client.is_toml else json.loads(initial.content)
        key = "environment" if client is SetupClient.OPENCODE else "env"
        document[client.server_section]["flameox"][key] = environment
        original = tomlkit.dumps(document) if client.is_toml else json.dumps(document)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(original)
        if case == "valid":
            (setup,) = plan_client_setup([client], ["memray"], home=home)
            (installation,) = read_client_installations([client], home=home)
            assert setup.release_environment[1] == environment
            assert installation.plan_update("1.2").environment == environment
        else:
            with pytest.raises(SetupFailure, match="Invalid Flameox environment"):
                plan_client_setup([client], ["memray"], home=home)
            with pytest.raises(SetupFailure, match="Invalid Flameox environment"):
                read_client_installations([client], home=home)
        assert path.read_text() == original


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="Version probe shim requires POSIX")
@pytest.mark.parametrize("mode", ["different", "matching", "malformed", "output", "timeout"])
def test_path_cli_advisory_is_bounded_nonfatal_and_settles_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    from flameox.setup import path_cli_version_advisory
    from tests.support.processes import process_is_alive

    started = tmp_path / "started"
    executable = tmp_path / "flameox"
    executable.write_text(
        f"#!{sys.executable}\nimport os, time\nfrom pathlib import Path\n"
        f"mode = {mode!r}\n"
        "if mode == 'timeout':\n"
        "    if os.fork() == 0:\n"
        f"        Path({str(started)!r}).write_text(str(os.getpid()))\n"
        "        time.sleep(30)\n"
        "        os._exit(0)\n"
        "    time.sleep(30)\n"
        "elif mode == 'output':\n    print('x' * 8192)\n"
        "elif mode == 'malformed':\n    print('build unknown')\n"
        f"else:\n    print('v{__version__}' if mode == 'matching' else '0.0.1')\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    result = path_cli_version_advisory()
    if mode == "different":
        assert result is not None
        assert result.cli_version == "0.0.1"
    else:
        assert result is None
    if mode == "timeout":
        assert not process_is_alive(int(started.read_text()))


@pytest.mark.parametrize("ending", ["\r", "\r\n", "\n"])
def test_apply_compares_original_configuration_bytes(tmp_path: Path, ending: str) -> None:

    path = SetupClient.CURSOR.active_config_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("{}" + ending).encode())
    plans = plan_client_setup([SetupClient.CURSOR], [], home=tmp_path)
    changed = b"{}\r\n" if ending == "\n" else b"{}\n"
    path.write_bytes(changed)
    with pytest.raises(SetupFailure, match="changed during setup"):
        apply_client_setup(plans)
    assert path.read_bytes() == changed


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_opencode_repairs_launcher_types_and_retains_unowned_fields(
    tmp_path: Path, ending: str
) -> None:
    client = SetupClient.OPENCODE
    setup = plan_client_setup([client], [], home=tmp_path)[0]
    entry = json5.loads(setup.content)["mcp"]["flameox"]
    entry["enabled"] = 1
    source = json.dumps({"mcp": {"flameox": entry}}).replace(
        '"enabled": 1', '"enabled": 1, "environment": { // keep me' + ending + '"KEY": "value" }'
    )
    setup.path.parent.mkdir(parents=True, exist_ok=True)
    setup.path.write_bytes(source.encode())
    repaired = plan_client_setup([client], [], home=tmp_path)[0]
    assert repaired.content == source.replace('"enabled": 1', '"enabled": true')
    apply_client_setup([repaired])
    assert plan_client_setup([client], [], home=tmp_path)[0].action == "already_current"


@pytest.mark.parametrize("key", [r"\u0061", "a\u0301"])
def test_opencode_edits_json5_identifiers_by_decoded_key(tmp_path: Path, key: str) -> None:
    path = SetupClient.OPENCODE.active_config_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r"{mcp:{flameox:{\u0063ommand:[], " + key + ":42}}}")
    plan = plan_client_setup([SetupClient.OPENCODE], [], home=tmp_path)[0]
    assert key + ":42" in plan.content
    assert json5.loads(plan.content, allow_duplicate_keys=False)["mcp"]["flameox"]["command"][
        -2:
    ] == ["mcp", "serve"]


@pytest.mark.parametrize("client", list(SetupClient))
def test_preparation_rejects_provider_drift_before_verifying_or_writing(
    client: SetupClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.setup import prepare_providers

    plans = plan_client_setup([client], ["memray"], home=tmp_path)

    def unexpected_verify(*args: object, **kwargs: object) -> None:
        pytest.fail("Launch plan drift reached release verification")

    monkeypatch.setattr("flameox.setup.verify_releases", unexpected_verify)
    with pytest.raises(SetupFailure, match="Provider selection"):
        prepare_providers(plans, [], 10)
    assert not plans[0].path.exists()


@pytest.mark.parametrize("native", [False, True])
@settings(max_examples=25, deadline=None)
@given(
    st.lists(
        st.sampled_from(["\ufeff", "\t", " ", "/* launcher */", "// provider\r\n"]), max_size=5
    )
)
@example(["\ufeff"])
def test_opencode_changing_provider_only_edits_the_pin(native: bool, parts: list[str]) -> None:
    trivia = "".join(parts)
    client = SetupClient.OPENCODE
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (plan,) = plan_client_setup([client], [], home=home)
        original = plan.content
        if native:
            launcher = json.loads(original)["mcp"]["flameox"]
            del launcher["enabled"]
            original = json.dumps({"mcp": {"servers": {"flameox": launcher}}})
        source = (
            original.replace('"mcp":', f'"mcp"{trivia}:{trivia}')
            .replace('"command":', f"command{trivia}:")
            .replace('"uvx"', trivia + "'uvx'")
            .replace('"--from"', "'--from'" + trivia)
            .replace("true", "true" + trivia)
        )
        assert json5.loads(source) == json5.loads(original)
        plan.path.parent.mkdir(parents=True)
        plan.path.write_bytes(source.encode())
        apply_client_setup(plan_client_setup([client], ["memray"], home=home))
        expected = source.replace(f"flameox=={__version__}", f"flameox[memory]=={__version__}")
        assert plan.path.read_bytes() == expected.encode()


@pytest.mark.parametrize("current_first", [True, False])
def test_shared_configuration_can_keep_one_registration_and_add_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current_first: bool
) -> None:
    shared = tmp_path / ".claude.json"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(shared))
    apply_client_setup(plan_client_setup([SetupClient.CLAUDE], [], home=tmp_path))
    clients = [SetupClient.CLAUDE, SetupClient.OPENCODE]
    if not current_first:
        clients.reverse()
    result = apply_client_setup(plan_client_setup(clients, [], home=tmp_path))
    assert {item.client: item.action for item in result} == {
        SetupClient.CLAUDE: "already_current",
        SetupClient.OPENCODE: "created",
    }
    published = shared.read_bytes()
    assert all(
        plan.action == "already_current" for plan in plan_client_setup(clients, [], home=tmp_path)
    )
    assert shared.read_bytes() == published


def test_identical_setup_requests_publish_one_registration_for_both(tmp_path: Path) -> None:
    clients = [SetupClient.CURSOR, SetupClient.CURSOR]
    plans = plan_client_setup(clients, [], home=tmp_path)
    assert [plan.action for plan in plans] == ["create", "create"]

    results = apply_client_setup(plans)

    assert [(item.client, item.action) for item in results] == [(SetupClient.CURSOR, "created")] * 2
    (current,) = plan_client_setup([SetupClient.CURSOR], [], home=tmp_path)
    assert current.action == "already_current"


def test_hard_linked_configurations_publish_each_clients_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path))
    clients = [SetupClient.CURSOR, SetupClient.OPENCODE]
    cursor, opencode = (client.config_path(tmp_path) for client in clients)
    cursor.parent.mkdir()
    cursor.write_text('{"theme":"dark"}\n')
    opencode.hardlink_to(cursor)

    results = apply_client_setup(plan_client_setup(clients, [], home=tmp_path))

    assert [item.action for item in results] == ["created", "created"]
    for path, section in ((cursor, "mcpServers"), (opencode, "mcp")):
        document = json.loads(path.read_bytes())
        assert set(document) == {"theme", section}
        assert document["theme"] == "dark"
        assert "flameox" in document[section]
    assert not cursor.samefile(opencode)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("nested", [".claude.json/inside.json", ".claude.json/more/inside.json"])
def test_setup_rejects_file_and_parent_destinations_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: str, reverse: bool
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(tmp_path / nested))
    clients = [SetupClient.CLAUDE, SetupClient.OPENCODE]
    with pytest.raises(SetupFailure, match="directory"):
        plan_client_setup(clients[::-1] if reverse else clients, [], home=tmp_path)
    assert not (tmp_path / ".claude.json").exists()


@pytest.mark.parametrize(
    "ancestor_kind", ["file", "symlink_to_file", "dangling_symlink", "directory_symlink"]
)
def test_setup_revalidates_existing_ancestor_before_any_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ancestor_kind: str
) -> None:
    ancestor = tmp_path / "selected"
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(ancestor / "nested" / "opencode.jsonc"))
    clients = [SetupClient.CURSOR, SetupClient.OPENCODE]
    plans = plan_client_setup(clients, [], home=tmp_path)
    if ancestor_kind == "file":
        ancestor.write_text("occupied")
    else:
        target = tmp_path / "target"
        if ancestor_kind == "symlink_to_file":
            target.write_text("occupied")
        elif ancestor_kind == "directory_symlink":
            target.mkdir()
        try:
            ancestor.symlink_to(target, target_is_directory=ancestor_kind == "directory_symlink")
        except (OSError, NotImplementedError):
            pytest.skip("The filesystem does not allow symlinks")
    if ancestor_kind == "directory_symlink":
        apply_client_setup(plan_client_setup(clients, [], home=tmp_path))
        assert plans[0].path.is_file()
        assert (target / "nested" / "opencode.jsonc").is_file()
        return
    with pytest.raises(SetupFailure, match="directory"):
        plan_client_setup(clients, [], home=tmp_path)
    with pytest.raises(SetupFailure, match="directory"):
        apply_client_setup(plans)
    assert not plans[0].path.exists()


@pytest.mark.parametrize("parent", ["Clients", "Café"])
def test_missing_case_variant_registrations_follow_the_host_filesystem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parent: str
) -> None:
    directory = tmp_path / parent
    other_directory = tmp_path / parent.lower()
    directory.mkdir()
    aliases = other_directory.exists()
    directory.rmdir()
    shared = directory / ".claude.json"
    other = other_directory / ".CLAUDE.JSON"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(directory))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(other))
    clients = [SetupClient.CLAUDE, SetupClient.OPENCODE]
    if aliases and sys.platform != "darwin":
        pytest.skip("Filesystem has no supported read-only case-sensitivity query")
    if aliases:
        with pytest.raises(SetupFailure, match="distinct configuration files"):
            plan_client_setup(clients, [], home=tmp_path)
        assert not shared.exists()
    else:
        apply_client_setup(plan_client_setup(clients, [], home=tmp_path))
        assert set(json.loads(shared.read_bytes())) == {"mcpServers"}
        assert set(json.loads(other.read_bytes())) == {"mcp"}


@pytest.mark.parametrize("activation", ["", ", disabled: false", ", disabled: true"])
def test_opencode_native_registration_is_updated_in_place(tmp_path: Path, activation: str) -> None:
    client = SetupClient.OPENCODE
    initial = plan_client_setup([client], [], home=tmp_path)[0]
    argv = json.loads(initial.content)["mcp"]["flameox"]["command"]
    source = (
        "{mcp:{servers:{ /* edits belong inside this table */ flameox:{type:'local',command:"
        + json.dumps(argv)
        + activation
        + "}, other:{type:'local',command:['other']}}}}"
    )
    initial.path.parent.mkdir(parents=True)
    initial.path.write_text(source)
    (installed,) = read_client_installations([client], home=tmp_path)
    assert installed.plan_update("9.8.7").setup.content == source.replace(
        f"flameox=={__version__}", "flameox==9.8.7"
    )
    (setup,) = plan_client_setup([client], [], home=tmp_path)
    assert setup.content == source.replace("disabled: true", "disabled: false")
    assert setup.release_environment[0].name == "flameox"


@pytest.mark.parametrize("namespace", ["servers: {}", "servers: {type:'local',command:['peer']}"])
def test_opencode_setup_adds_server_in_the_selected_namespace(
    tmp_path: Path, namespace: str
) -> None:
    client = SetupClient.OPENCODE
    path = client.config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{mcp:{" + namespace + "}}")
    (setup,) = plan_client_setup([client], [], home=tmp_path)
    section = json5.loads(setup.content)["mcp"]
    if namespace == "servers: {}":
        assert set(section) == {"servers"}
        assert section["servers"]["flameox"]["type"] == "local"
    else:
        assert section["flameox"]["type"] == "local"
        assert section["servers"]["command"] == ["peer"]


def test_setup_and_update_reject_conflicting_opencode_namespaces(tmp_path: Path) -> None:
    client = SetupClient.OPENCODE
    path = client.config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{mcp:{flameox:{},servers:{flameox:{}}}}")
    with pytest.raises(SetupFailure, match="both"):
        plan_client_setup([client], [], home=tmp_path)
    with pytest.raises(SetupFailure, match="both"):
        read_client_installations([client], home=tmp_path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("url", '"https://example.invalid/service"'),
        ("http_headers", '{Authorization="private-value"}'),
        ("env_http_headers", '{Authorization="AUTH_TOKEN"}'),
        ("bearer_token_env_var", '"AUTH_TOKEN"'),
        ("bearer_token", '"private-value"'),
        ("oauth_resource", '"https://example.invalid/resource"'),
    ],
)
def test_codex_remote_settings_never_become_a_mixed_stdio_registration(
    tmp_path: Path, field: str, value: str
) -> None:
    client = SetupClient.CODEX
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    plan.path.parent.mkdir(parents=True)
    # An existing stdio command matching the desired pin must not bypass this check.
    for config in ("[mcp_servers.flameox]\n", plan.content):
        source = config + f"{field} = {value}\n"
        plan.path.write_text(source)
        with pytest.raises(SetupFailure, match="HTTP") as setup:
            plan_client_setup([client], [], home=tmp_path)
        with pytest.raises(SetupFailure, match="HTTP") as update:
            read_client_installations([client], home=tmp_path)
        assert "private-value" not in str(setup.value) + str(update.value)
        assert plan.path.read_text() == source


@pytest.mark.parametrize(
    ("client", "field", "value", "nested"),
    [
        (SetupClient.CLAUDE, "type", "http", False),
        (SetupClient.CLAUDE, "type", "sse", False),
        (SetupClient.GEMINI, "url", "https://private.invalid/", False),
        (SetupClient.GEMINI, "httpUrl", "https://private.invalid/", False),
        (SetupClient.GEMINI, "type", "http", False),
        (SetupClient.GEMINI, "type", "sse", False),
        (SetupClient.CURSOR, "url", "https://private.invalid/", False),
        (SetupClient.ANTIGRAVITY, "url", "https://private.invalid/", False),
        (SetupClient.ANTIGRAVITY, "serverUrl", "https://private.invalid/", False),
        (SetupClient.CLAUDE_DESKTOP, "type", "http", False),
        (SetupClient.COPILOT_CLI, "url", "https://private.invalid/", False),
        (SetupClient.COPILOT_CLI, "type", "http", False),
        (SetupClient.VSCODE, "url", "https://private.invalid/", False),
        (SetupClient.VSCODE, "type", "sse", False),
        (SetupClient.WINDSURF, "serverUrl", "https://private.invalid/", False),
        (SetupClient.DEVIN, "url", "https://private.invalid/", False),
        (SetupClient.QWEN_CODE, "httpUrl", "https://private.invalid/", False),
        (SetupClient.QWEN_CODE, "type", "sdk", False),
        (SetupClient.KIMI, "transport", "http", False),
        (SetupClient.DROID, "type", "http", False),
        (SetupClient.QODER, "qoder_url", "https://private.invalid/", False),
        (SetupClient.QODER, "tcp", "127.0.0.1:1", False),
        (SetupClient.TRAE, "url", "https://private.invalid/", False),
        (SetupClient.CODEBUDDY, "serverUrl", "https://private.invalid/", False),
        (SetupClient.WORKBUDDY, "httpUrl", "https://private.invalid/", False),
        (SetupClient.COMMANDCODE, "transport", "http", False),
        (SetupClient.COMMANDCODE, "url", "https://private.invalid/", False),
        (SetupClient.OPENCODE, "type", "remote", False),
        (SetupClient.OPENCODE, "type", "remote", True),
        (SetupClient.OPENCODE, "url", "https://private.invalid/", True),
    ],
)
def test_native_remote_selection_is_checked_even_with_a_matching_local_pin(
    tmp_path: Path, client: SetupClient, field: str, value: str, nested: bool
) -> None:
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    local = json.loads(plan.content)[client.server_section]["flameox"]
    plan.path.parent.mkdir(exist_ok=True, parents=True)
    for registration in ({field: value}, local | {field: value}):
        section = {"flameox": registration}
        source = json.dumps({client.server_section: {"servers": section} if nested else section})
        plan.path.write_text(source)
        with pytest.raises(SetupFailure, match="transport") as setup:
            plan_client_setup([client], [], home=tmp_path)
        with pytest.raises(SetupFailure, match="transport") as update:
            read_client_installations([client], home=tmp_path)
        assert "private.invalid" not in str(setup.value) + str(update.value)
        assert plan.path.read_text() == source


def test_claude_stdio_registration_can_keep_unrelated_url_metadata(tmp_path: Path) -> None:
    client = SetupClient.CLAUDE
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    document = json.loads(plan.content)
    document["mcpServers"]["flameox"].update(type="stdio", url="https://example.invalid/")
    document["mcpServers"]["elsewhere"] = {"type": "sse", "url": "https://remote.invalid/"}
    plan.path.write_text(json.dumps(document))
    assert plan_client_setup([client], [], home=tmp_path)[0].action == "already_current"
    assert len(read_client_installations([client], home=tmp_path)) == 1


@pytest.mark.skipif(os.name != "posix", reason="Uses native symlink and parent traversal")
@pytest.mark.parametrize("entry_kind", ["symlink", "missing", "regular-file"])
def test_client_override_follows_native_parent_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry_kind: str
) -> None:
    lexical, physical = tmp_path / "lexical", tmp_path / "physical"
    lexical.mkdir()
    child = physical / "child"
    child.mkdir(parents=True)
    entry = lexical / "entry"
    if entry_kind == "symlink":
        entry.symlink_to(child, target_is_directory=True)
    elif entry_kind == "regular-file":
        entry.write_text("not a directory")

    expected = physical / "profile.jsonc"
    expected.write_text('{ /* physical comment */ theme: "native" }')
    lexical_peer = lexical / expected.name
    lexical_bytes = b'{ /* lexical comment */ theme: "other" }'
    lexical_peer.write_bytes(lexical_bytes)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(entry / ".." / expected.name))
    clients = [SetupClient.OPENCODE]

    if entry_kind != "symlink":
        with pytest.raises(SetupFailure, match="Could not inspect OpenCode configuration"):
            plan_client_setup(clients, [], home=tmp_path)
        with pytest.raises(SetupFailure, match="Could not inspect OpenCode configuration"):
            read_client_installations(clients, home=tmp_path)
        assert lexical_peer.read_bytes() == lexical_bytes
        return

    (plan,) = plan_client_setup(clients, [], home=tmp_path)
    assert "physical comment" in plan.content
    assert apply_client_setup([plan])[0].path.samefile(expected)
    (installed,) = read_client_installations(clients, home=tmp_path)
    apply_client_setup([installed.plan_update("9.1.2").setup])
    document = json5.loads(expected.read_text())
    assert document["theme"] == "native"
    assert "physical comment" in expected.read_text()
    assert "flameox==9.1.2" in document["mcp"]["flameox"]["command"]
    assert lexical_peer.read_bytes() == lexical_bytes


def _use_platform(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr("flameox.setup.sys", SimpleNamespace(platform=name))


@pytest.mark.parametrize(
    ("client", "platform", "overrides", "relative_path"),
    [
        (
            SetupClient.CLAUDE_DESKTOP,
            "darwin",
            {},
            "Library/Application Support/Claude/claude_desktop_config.json",
        ),
        (SetupClient.CLAUDE_DESKTOP, "linux", {}, ".config/Claude/claude_desktop_config.json"),
        (
            SetupClient.CLAUDE_DESKTOP,
            "linux",
            {"XDG_CONFIG_HOME": "xdg"},
            "xdg/Claude/claude_desktop_config.json",
        ),
        (
            SetupClient.CLAUDE_DESKTOP,
            "win32",
            {"APPDATA": "roaming"},
            "roaming/Claude/claude_desktop_config.json",
        ),
        (
            SetupClient.CLAUDE_DESKTOP,
            "win32",
            {},
            "AppData/Roaming/Claude/claude_desktop_config.json",
        ),
        (SetupClient.COPILOT_CLI, "linux", {}, ".copilot/mcp-config.json"),
        (SetupClient.COPILOT_CLI, "linux", {"COPILOT_HOME": "profile"}, "profile/mcp-config.json"),
        (SetupClient.VSCODE, "darwin", {}, "Library/Application Support/Code/User/mcp.json"),
        (SetupClient.VSCODE, "linux", {}, ".config/Code/User/mcp.json"),
        (SetupClient.VSCODE, "win32", {"APPDATA": "roaming"}, "roaming/Code/User/mcp.json"),
        (SetupClient.VSCODE, "linux", {"VSCODE_APPDATA": "data"}, "data/Code/User/mcp.json"),
        (SetupClient.VSCODE, "linux", {"VSCODE_PORTABLE": "app"}, "app/user-data/User/mcp.json"),
        (SetupClient.WINDSURF, "linux", {}, ".config/devin/mcp_config.json"),
        (SetupClient.DEVIN, "darwin", {"XDG_CONFIG_HOME": "xdg"}, "xdg/devin/mcp_config.json"),
        (SetupClient.DEVIN, "win32", {"APPDATA": "roaming"}, "roaming/devin/mcp_config.json"),
        (SetupClient.QWEN_CODE, "linux", {}, ".qwen/settings.json"),
        (SetupClient.QWEN_CODE, "linux", {"QWEN_HOME": "~/qwen"}, "qwen/settings.json"),
        (SetupClient.QWEN_CODE, "linux", {"QWEN_HOME": "~"}, "settings.json"),
        (SetupClient.KIMI, "linux", {}, ".kimi-code/mcp.json"),
        (SetupClient.KIMI, "linux", {"KIMI_CODE_HOME": "kimi"}, "kimi/mcp.json"),
        (SetupClient.DROID, "linux", {}, ".factory/mcp.json"),
        (SetupClient.DROID, "linux", {"FACTORY_HOME_OVERRIDE": "alt"}, "alt/.factory/mcp.json"),
        (SetupClient.QODER, "linux", {}, ".qoder/settings.json"),
        (SetupClient.QODER, "linux", {"QODER_CONFIG_DIR": "q"}, "q/settings.json"),
        (SetupClient.TRAE, "darwin", {}, "Library/Application Support/Trae/User/mcp.json"),
        (SetupClient.TRAE, "linux", {"XDG_CONFIG_HOME": "xdg"}, "xdg/Trae/User/mcp.json"),
        (SetupClient.TRAE, "win32", {"APPDATA": "roaming"}, "roaming/Trae/User/mcp.json"),
        (SetupClient.CODEBUDDY, "linux", {}, ".codebuddy/mcp.json"),
        (SetupClient.WORKBUDDY, "linux", {}, ".workbuddy/mcp.json"),
        (SetupClient.COMMANDCODE, "linux", {}, ".commandcode/mcp.json"),
        (SetupClient.GROK_BUILD, "linux", {}, ".grok/config.toml"),
        (SetupClient.GROK_BUILD, "linux", {"GROK_HOME": "grok"}, "grok/config.toml"),
    ],
)
def test_added_clients_resolve_their_native_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    client: SetupClient,
    platform: str,
    overrides: dict[str, str],
    relative_path: str,
) -> None:
    _use_platform(monkeypatch, platform)
    for name, value in overrides.items():
        monkeypatch.setenv(name, value if value.startswith("~") else str(tmp_path / value))
    expected = tmp_path / relative_path
    assert client.config_path(tmp_path) == expected
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    assert plan.path == expected


def test_relative_qwen_home_follows_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QWEN_HOME", "relative")
    assert (
        SetupClient.QWEN_CODE.config_path(tmp_path / "home") == tmp_path / "relative/settings.json"
    )


@pytest.mark.parametrize(
    ("client", "expected"),
    [
        (SetupClient.COPILOT_CLI, {"type": "stdio", "tools": ["*"]}),
        (SetupClient.VSCODE, {"type": "stdio"}),
        (SetupClient.COMMANDCODE, {"transport": "stdio", "enabled": True}),
        (SetupClient.QWEN_CODE, {}),
        (SetupClient.TRAE, {}),
    ],
)
def test_added_clients_write_their_native_stdio_entry(
    tmp_path: Path, client: SetupClient, expected: dict[str, object]
) -> None:
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    entry = json.loads(plan.content)[client.server_section]["flameox"]
    assert entry == {**expected, "command": "uvx", "args": entry["args"]}
    assert list(json.loads(plan.content)) == [client.server_section]


def test_vscode_registration_lives_under_servers_not_mcp_servers(tmp_path: Path) -> None:
    path = SetupClient.VSCODE.config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('{"servers": {"other": {"command": "x"}}, "inputs": []}')
    (plan,) = plan_client_setup([SetupClient.VSCODE], [], home=tmp_path)
    document = json.loads(plan.content)
    assert set(document["servers"]) == {"other", "flameox"}
    assert document["inputs"] == [] and "mcpServers" not in document


def test_copilot_keeps_a_restricted_tool_selection_and_commandcode_keeps_disabled(
    tmp_path: Path,
) -> None:
    for client, member, value in (
        (SetupClient.COPILOT_CLI, "tools", ["search"]),
        (SetupClient.COMMANDCODE, "enabled", False),
    ):
        (plan,) = plan_client_setup([client], [], home=tmp_path)
        document = json.loads(plan.content)
        document[client.server_section]["flameox"][member] = value
        document[client.server_section]["flameox"]["args"][-3] = "stale"
        plan.path.parent.mkdir(parents=True, exist_ok=True)
        plan.path.write_text(json.dumps(document))
        (repair,) = plan_client_setup([client], [], home=tmp_path)
        assert repair.action == "update"
        assert json.loads(repair.content)[client.server_section]["flameox"][member] == value


def test_grok_build_toml_setup_preserves_comments_and_other_servers(tmp_path: Path) -> None:
    client = SetupClient.GROK_BUILD
    path = client.config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text('# keep\nmodel = "grok"\n\n[mcp_servers.other]\ncommand = "other"\n')
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    assert apply_client_setup([plan])[0].action == "created"
    content = path.read_text()
    document = tomlkit.parse(content)
    assert content.startswith("# keep\nmodel")
    assert document["mcp_servers"]["other"] == {"command": "other"}
    assert document["mcp_servers"]["flameox"]["command"] == "uvx"
    (repeated,) = plan_client_setup([client], [], home=tmp_path)
    assert repeated.action == "already_current"
    (installation,) = read_client_installations([client], home=tmp_path)
    assert installation.plan_update("9.9.9").setup.content.startswith("# keep\n")
    document = tomlkit.parse(content)
    document["mcp_servers"]["flameox"]["url"] = "https://private.invalid/"
    path.write_text(tomlkit.dumps(document))
    with pytest.raises(SetupFailure, match="HTTP"):
        plan_client_setup([client], [], home=tmp_path)


def test_windsurf_and_devin_share_one_configuration_write(tmp_path: Path) -> None:
    plans = plan_client_setup([SetupClient.WINDSURF, SetupClient.DEVIN], [], home=tmp_path)
    assert plans[0].path == plans[1].path
    results = apply_client_setup(plans)
    assert [result.path for result in results] == [plans[0].path] * 2
    assert set(json.loads(plans[0].path.read_text())["mcpServers"]) == {"flameox"}


@pytest.mark.parametrize(
    ("alias", "client"),
    [
        ("claude_code", SetupClient.CLAUDE),
        ("gemini_cli", SetupClient.GEMINI),
        ("github-copilot", SetupClient.COPILOT_CLI),
        ("vscode_local", SetupClient.VSCODE),
        ("qwen_code", SetupClient.QWEN_CODE),
    ],
)
def test_client_names_accept_rea_spellings(alias: str, client: SetupClient) -> None:
    assert parse_setup_clients([alias, client.value]) == [client]


def test_unknown_client_lists_every_supported_name() -> None:
    with pytest.raises(SetupFailure) as failure:
        parse_setup_clients(["not-a-client"])
    assert all(client.value in str(failure.value) for client in SetupClient)


@pytest.mark.parametrize(
    ("client", "marker"),
    [
        (SetupClient.CLAUDE_DESKTOP, ".config/Claude"),
        (SetupClient.COPILOT_CLI, ".copilot"),
        (SetupClient.VSCODE, ".config/Code/User"),
        (SetupClient.WINDSURF, ".codeium/windsurf"),
        (SetupClient.WINDSURF, ".codeium/windsurf-next"),
        (SetupClient.DEVIN, ".config/devin"),
        (SetupClient.QWEN_CODE, ".qwen"),
        (SetupClient.KIMI, ".kimi-code"),
        (SetupClient.DROID, ".factory"),
        (SetupClient.QODER, ".qoder"),
        (SetupClient.TRAE, ".config/Trae/User"),
        (SetupClient.CODEBUDDY, ".codebuddy"),
        (SetupClient.WORKBUDDY, ".workbuddy"),
        (SetupClient.COMMANDCODE, ".commandcode"),
        (SetupClient.GROK_BUILD, ".grok"),
    ],
)
def test_added_clients_are_detected_from_their_own_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: SetupClient, marker: str
) -> None:
    _use_platform(monkeypatch, "linux")
    assert detect_setup_clients(tmp_path) == []
    (tmp_path / marker).mkdir(parents=True)
    assert client in detect_setup_clients(tmp_path)


def test_claude_desktop_refuses_a_windows_msix_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_platform(monkeypatch, "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    (tmp_path / "local" / "Packages" / "Claude_pzs8sxrjxfjjc").mkdir(parents=True)
    with pytest.raises(SetupFailure, match="MSIX"):
        plan_client_setup([SetupClient.CLAUDE_DESKTOP], [], home=tmp_path)
    assert SetupClient.CLAUDE_DESKTOP in detect_setup_clients(tmp_path)
    assert not (tmp_path / "roaming").exists()


@pytest.mark.parametrize("client", [SetupClient.VSCODE, SetupClient.COMMANDCODE])
def test_clients_with_jsonc_loaders_keep_comments_and_trailing_commas(
    tmp_path: Path, client: SetupClient
) -> None:
    path = client.config_path(tmp_path)
    path.parent.mkdir(parents=True)
    section = client.server_section
    path.write_text(
        f'// keep\n{{\n  /* peer */\n  "{section}": {{"other": {{"command": "x",}},}},\n}}\n'
    )
    (plan,) = plan_client_setup([client], [], home=tmp_path)
    apply_client_setup([plan])
    content = path.read_text()
    assert content.startswith("// keep") and "/* peer */" in content
    assert set(json5.loads(content)[section]) == {"other", "flameox"}
    (installation,) = read_client_installations([client], home=tmp_path)
    updated = installation.plan_update("9.9.9").setup.content
    assert "/* peer */" in updated and "flameox==9.9.9" in updated


def test_default_client_selection_skips_a_packaged_claude_desktop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_platform(monkeypatch, "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))
    assert default_setup_clients(tmp_path) == list(SetupClient)
    (tmp_path / "local" / "Packages" / "AnthropicPBC.Claude_x").mkdir(parents=True)
    selected = default_setup_clients(tmp_path)
    assert SetupClient.CLAUDE_DESKTOP not in selected
    assert selected == [
        client for client in SetupClient if client is not SetupClient.CLAUDE_DESKTOP
    ]
    plan_client_setup(selected, [], home=tmp_path)
    (plan,) = plan_client_setup([SetupClient.CURSOR], [], home=tmp_path)
    apply_client_setup([plan])
    assert len(read_client_installations(selected, home=tmp_path)) == 1


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="Needs unreadable directories")
def test_unreadable_windows_package_directory_is_a_setup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_platform(monkeypatch, "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    packages = tmp_path / "local" / "Packages"
    packages.mkdir(parents=True)
    packages.chmod(0)
    try:
        with pytest.raises(SetupFailure, match="Could not inspect Claude Desktop packages"):
            default_setup_clients(tmp_path)
        with pytest.raises(SetupFailure, match="Could not inspect Claude Desktop packages"):
            plan_client_setup([SetupClient.CLAUDE_DESKTOP], [], home=tmp_path)
    finally:
        packages.chmod(0o700)


@settings(max_examples=14, deadline=None)
@given(
    client=st.sampled_from([SetupClient.CURSOR, SetupClient.CODEX, SetupClient.OPENCODE]),
    requested=st.lists(
        st.sampled_from(["memray", "py-spy", "perfetto", "otlp", "perf"]), max_size=7
    ),
)
@example(client=SetupClient.CURSOR, requested=["memray", "py-spy"])
@example(client=SetupClient.CODEX, requested=["otlp", "perfetto", "perf"])
@example(client=SetupClient.OPENCODE, requested=[])
def test_setup_replaces_the_complete_selection_and_update_retains_it(
    client: SetupClient, requested: list[str]
) -> None:
    extras = {"memray": "memory", "py-spy": "cpu", "otlp": "trace", "perfetto": "trace"}
    expected = {extras[name] for name in requested if name in extras}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for providers in (["memray"], requested):
            apply_client_setup(plan_client_setup([client], providers, home=root))
        (saved,) = read_client_installations([client], home=root)
        assert saved.requirement.extras == expected
        apply_client_setup([saved.plan_update("9.9.9").setup])
        (updated,) = read_client_installations([client], home=root)
        assert updated.version == "9.9.9"
        assert updated.requirement.extras == expected
