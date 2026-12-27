from __future__ import annotations

import io
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import json5
import pytest
import tomlkit
from click import unstyle
from hypothesis import example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from flameox.cli import app
from flameox.providers.environment import SetupFailure
from flameox.setup import (
    SETUP_CLIENTS,
    ClientUpdatePlan,
    SetupClient,
    apply_client_setup,
    plan_client_setup,
    read_client_installations,
)
from flameox.updates import latest_release_version, prepare_updated_releases


def plan_client_update(
    clients: list[SetupClient], version: str, *, home: Path
) -> list[ClientUpdatePlan]:
    return [item.plan_update(version) for item in read_client_installations(clients, home=home)]


@pytest.mark.parametrize("section", [{}, {"flameox": None}], ids=["absent", "explicit-null"])
def test_update_distinguishes_absent_and_invalid_registrations_across_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, section: dict[str, None]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (valid,) = apply_client_setup(plan_client_setup([SetupClient.CURSOR], []))
    other = tmp_path / "opencode.json"
    other.write_text(json.dumps({"mcp": section}))
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG", str(other))
    originals = {path: path.read_bytes() for path in (valid.path, other)}

    def latest() -> str:
        assert "flameox" not in section, "invalid registration reached release discovery"
        return "1.2.3"

    monkeypatch.setattr("flameox.cli.latest_release_version", latest)
    result = CliRunner().invoke(
        app, ["update", "--client", "cursor", "--client", "opencode", "--check", "--json"]
    )
    if "flameox" in section:
        assert result.exit_code == 2, result.exception
        assert "Unrecognized Flameox launcher" in result.output
    else:
        assert result.exit_code == 0, result.output
        assert [item["id"] for item in json.loads(result.stdout)["clients"]] == ["cursor"]
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize("client", SETUP_CLIENTS)
def test_update_preserves_providers_client_settings_and_disabled_state(
    tmp_path: Path, client: SetupClient
) -> None:
    initial = plan_client_setup([client], ["memray", "py-spy"], home=tmp_path)[0]
    apply_client_setup([initial])
    source = initial.path.read_text()
    document = tomlkit.parse(source) if client.is_toml else json5.loads(source)
    section = document[client.server_section]
    entry = section["flameox"]
    environment_key = "environment" if client is SetupClient.OPENCODE else "env"
    entry[environment_key] = {"KEEP": "value"}
    if client is SetupClient.OPENCODE:
        entry["enabled"] = False
        entry["command"].append('--limits={"max_rows":10}')
    else:
        entry["args"].extend(["--limits", '{"max_rows":10}'])
    source = tomlkit.dumps(document) if client.is_toml else json.dumps(document)
    if client.is_toml or client is SetupClient.OPENCODE:
        source = ("# keep comment\n" if client.is_toml else "// keep comment\n") + source
    initial.path.write_text(source)

    planned = plan_client_update([client], "9.8.7", home=tmp_path)
    assert planned[0].requirement == "flameox[cpu,memory]==9.8.7"
    assert planned[0].environment == {"KEEP": "value"}
    assert initial.path.read_text() == source
    apply_client_setup([plan.setup for plan in planned])
    content = initial.path.read_text()
    updated = tomlkit.parse(content) if client.is_toml else json5.loads(content)
    updated_section = updated[client.server_section]
    expected = entry.copy()
    if client is SetupClient.OPENCODE:
        expected["command"][6] = "flameox[cpu,memory]==9.8.7"
    else:
        expected["args"][5] = "flameox[cpu,memory]==9.8.7"
    assert updated_section["flameox"] == expected
    if client.is_toml or client is SetupClient.OPENCODE:
        assert "keep comment" in content
    repeated = plan_client_update([client], "9.8.7", home=tmp_path)
    assert repeated[0].setup.action == "already_current"
    assert repeated[0].setup.content == content


@given(
    release=st.lists(st.integers(min_value=0, max_value=99), min_size=1, max_size=4),
    zeroes=st.integers(min_value=1, max_value=4),
    suffix=st.sampled_from(["", "a1", "rc2", ".post3", ".dev4"]),
)
def test_equivalent_update_preserves_the_registered_pin(
    release: list[int], zeroes: int, suffix: str
) -> None:
    base = ".".join(map(str, release))
    installed_version = base + ".0" * zeroes + suffix
    selected_version = base + suffix
    with TemporaryDirectory() as directory:
        home = Path(directory)
        (initial,) = plan_client_setup([SetupClient.CURSOR], ["memray"], home=home)
        registered_pin = f"flameox[memory]=={installed_version}"
        original = initial.content.replace(str(initial.release_environment[0]), registered_pin)
        initial.path.parent.mkdir(parents=True)
        initial.path.write_text(original)

        (plan,) = plan_client_update([SetupClient.CURSOR], selected_version, home=home)

        assert plan.setup.action == "already_current"
        assert plan.setup.content == original
        assert plan.requirement == registered_pin


@pytest.mark.parametrize("option", ["--check", "--dry-run"])
@pytest.mark.parametrize(
    ("older", "target", "newer"),
    [
        ("1.2.9", "1.2.10", "1.2.11"),
        ("1.2.3rc1", "1.2.3", "1.2.3.post1"),
        ("9.9.9", "1!1.0", "2!0.1"),
        ("1.8", "1.9", "1.10.dev1"),
    ],
)
def test_update_preview_preserves_newer_releases_and_does_not_prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    option: str,
    older: str,
    target: str,
    newer: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    plans = plan_client_setup([SetupClient.CURSOR, SetupClient.CODEX], [], home=tmp_path)
    apply_client_setup(plans)
    for client, pin in ((SetupClient.CURSOR, older), (SetupClient.CODEX, newer)):
        apply_client_setup([plan_client_update([client], pin, home=tmp_path)[0].setup])
    originals = {plan.path: plan.path.read_text() for plan in plans}
    monkeypatch.setattr("flameox.cli.latest_release_version", lambda: target)
    monkeypatch.setattr(
        "flameox.cli.prepare_updated_releases",
        lambda *_args: pytest.fail("preview prepared release"),
    )

    result = CliRunner().invoke(app, ["update", option, "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["update_available"] is True
    assert payload["restart_required"] is False
    assert {
        row["id"]: (row["previous_version"], row["status"], row["requirement"])
        for row in payload["clients"]
    } == {
        "cursor": (older, "update_available", f"flameox=={target}"),
        "codex": (newer, "already_current", f"flameox=={newer}"),
    }
    assert {path: path.read_text() for path in originals} == originals


def test_update_prepares_all_environments_before_writing_and_allows_explicit_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    plans = plan_client_setup([SetupClient.CURSOR], ["memray"], home=tmp_path)
    plans += plan_client_setup([SetupClient.CODEX], ["py-spy"], home=tmp_path)
    apply_client_setup(plans)
    originals = {plan.path: plan.path.read_text() for plan in plans}
    monkeypatch.setattr(
        "flameox.cli.latest_release_version", lambda: pytest.fail("explicit release contacted PyPI")
    )

    def fail_preparation(plans: list[ClientUpdatePlan], timeout: int) -> None:
        assert {plan.requirement for plan in plans} == {
            "flameox[memory]==0.1.0",
            "flameox[cpu]==0.1.0",
        }
        assert {path: path.read_text() for path in originals} == originals
        raise SetupFailure("second environment failed")

    monkeypatch.setattr("flameox.cli.prepare_updated_releases", fail_preparation)
    runner = CliRunner()
    failure = runner.invoke(app, ["update", "--version", "0.1.0", "--json"])
    assert failure.exit_code == 2, failure.output
    assert "second environment failed" in failure.output
    assert {path: path.read_text() for path in originals} == originals

    def edit_during_preparation(*_args: object) -> None:
        plans[-1].path.write_text(originals[plans[-1].path] + "\n# user edit\n")

    monkeypatch.setattr("flameox.cli.prepare_updated_releases", edit_during_preparation)
    conflict = runner.invoke(app, ["update", "--version", "0.1.0", "--json"])
    assert conflict.exit_code == 2, conflict.output
    assert "configuration changed" in conflict.output
    assert plans[0].path.read_text() == originals[plans[0].path]
    assert plans[-1].path.read_text().endswith("# user edit\n")
    plans[-1].path.write_text(originals[plans[-1].path])

    monkeypatch.setattr("flameox.cli.prepare_updated_releases", lambda *_args: None)
    success = runner.invoke(app, ["update", "--version", "0.1.0", "--json"])
    assert success.exit_code == 0, success.output
    payload = json.loads(success.stdout)
    assert payload["restart_required"] is True
    assert all(client["status"] == "updated" for client in payload["clients"])
    assert all("==0.1.0" in path.read_text() for path in originals)
    assert not SetupClient.CLAUDE.config_path(tmp_path).exists()


@pytest.mark.parametrize(
    "kind",
    [
        "custom",
        "duplicate",
        "symlink",
        "missing",
        "old_launcher",
        ["--help"],
        ["unexpected"],
        ["--limits"],
        ["--limits", "[]"],
        ["--limits", '{"max_rows":0}'],
        ['--limits={"max_rows":1,"max_rows":2}'],
        ["--limits=invalid"],
        ["--limits", "{}", "--help"],
    ],
)
def test_update_rejects_unrecognized_registration_before_release_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str | list[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    config = SetupClient.CURSOR.config_path(tmp_path)
    config.parent.mkdir(parents=True)
    if isinstance(kind, list):
        (plan,) = plan_client_setup([SetupClient.CURSOR], [], home=tmp_path)
        document = json.loads(plan.content)
        document["mcpServers"]["flameox"]["args"].extend(kind)
        config.write_text(json.dumps(document))
    elif kind == "custom":
        config.write_text('{"mcpServers":{"flameox":{"command":"custom","args":[]}}}')
    elif kind == "old_launcher":
        config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "flameox": {
                            "command": "uvx",
                            "args": [
                                "--python",
                                "3.12",
                                "--from",
                                "flameox==0.1.0",
                                "flameox",
                                "mcp",
                                "serve",
                            ],
                        }
                    }
                }
            )
        )
    elif kind == "duplicate":
        config.write_text('{"mcpServers":{},"mcpServers":{}}')
    elif kind == "symlink":
        target = tmp_path / "config.json"
        target.write_text("{}")
        config.symlink_to(target)
    monkeypatch.setattr(
        "flameox.cli.latest_release_version",
        lambda: pytest.fail("invalid registration contacted PyPI"),
    )
    original = config.read_bytes() if config.exists() else None
    result = CliRunner().invoke(app, ["update", "--client", "cursor", "--check"])
    assert result.exit_code == 2, result.output
    assert "Traceback" not in result.output
    if isinstance(kind, list):
        assert "Flameox launcher" in result.output
    assert (config.read_bytes() if config.exists() else None) == original


@pytest.mark.parametrize(
    "payload",
    [
        b'{"info":{"name":"other","version":"1.2.3"}}',
        b'{"info":{"name":"flameox","version":"1.2.3rc1"}}',
        b'{"info":{"name":"flameox","version":null}}',
        b"[]",
        b'{"info":{"name":"flameox","version":"0","version":"1.2.3"}}',
    ],
)
def test_release_check_rejects_invalid_pypi_metadata(
    monkeypatch: pytest.MonkeyPatch, payload: bytes
) -> None:
    monkeypatch.setattr("flameox.updates.urlopen", lambda *_args, **_kwargs: io.BytesIO(payload))
    with pytest.raises(SetupFailure):
        latest_release_version()


_RELEASE_RESPONSE_BODY = b'{"info":{"name":"flameox","version":"1.2.3"}}'

_BODY_LENGTH = len(_RELEASE_RESPONSE_BODY)


@pytest.mark.parametrize(
    ("wire", "complete"),
    [
        pytest.param(b"", False, id="closed-before-headers"),
        pytest.param(
            b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n20\r\n{"info":',
            False,
            id="closed-during-chunk",
        ),
        *(
            pytest.param(
                f"HTTP/1.1 {status}\r\nContent-Length: {_BODY_LENGTH + missing}\r\n".encode()
                + extra
                + b"\r\n"
                + _RELEASE_RESPONSE_BODY,
                status == "200 OK" and missing == 0,
                id=f"{status}-missing-{missing}",
            )
            for status, extra in [
                ("200 OK", b""),
                (
                    "206 Partial Content",
                    f"Content-Range: bytes 0-{_BODY_LENGTH - 1}/{_BODY_LENGTH + 10}\r\n".encode(),
                ),
            ]
            for missing in [0, 1]
        ),
    ],
)
def test_update_requires_complete_http_metadata_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: bytes, complete: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    (config,) = apply_client_setup(plan_client_setup([SetupClient.CURSOR], []))
    original = config.path.read_bytes()
    monkeypatch.setattr(
        "flameox.cli.prepare_updated_releases",
        lambda *_args: pytest.fail("the check reached release preparation"),
    )

    class UpdateResponse(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.wfile.write(wire)

    with HTTPServer(("127.0.0.1", 0), UpdateResponse) as server, ThreadPoolExecutor() as pool:
        server.timeout = 3
        monkeypatch.setattr(
            "flameox.updates.LATEST_RELEASE_URL", f"http://127.0.0.1:{server.server_port}/"
        )
        request = pool.submit(server.handle_request)
        command = ["update", "--client", "cursor"]
        if complete:
            command += ["--check", "--json"]
        result = CliRunner().invoke(app, command)
        request.result(timeout=3)

    if complete:
        assert result.exit_code == 0, result.exception
        assert json.loads(result.stdout)["target_version"] == "1.2.3"
    else:
        assert result.exit_code == 2, result.exception
        message = unstyle(result.output)
        assert "Could not check the latest Flameox release" in message
        assert "--version" in message
    assert config.path.read_bytes() == original


@pytest.mark.parametrize("client", [SetupClient.CODEX, SetupClient.OPENCODE])
def test_update_preserves_internal_launcher_comments(tmp_path: Path, client: SetupClient) -> None:
    config = client.config_path(tmp_path)
    config.parent.mkdir(parents=True)
    if client is SetupClient.CODEX:
        source = """[mcp_servers.flameox]
command = "uvx"
args = [
  "--no-config", "--no-sources", "--python", "3.12", "--from",
  "flameox[cpu]==0.1.0", # provider rationale
  "flameox", "mcp", "serve",
]
"""
    else:
        source = """{
  "mcp": {
    "flameox": {
      // disabled until next experiment
      "enabled": false,
      "type": "local",
      "command": [
        "uvx", "--no-config", "--no-sources", "--python", "3.12", "--from",
        "flameox[cpu]==0.1.0", // provider rationale
        "flameox", "mcp", "serve"
      ]
    }
  }
}"""
    config.write_text(source)
    installation = read_client_installations([client], home=tmp_path)[0]
    planned = installation.plan_update("1.2.3")
    assert "provider rationale" in planned.setup.content
    assert "--no-config" in planned.setup.content
    assert "flameox[cpu]==1.2.3" in planned.setup.content
    if client is SetupClient.OPENCODE:
        assert "disabled until next experiment" in planned.setup.content
    # Planning is repeatable from the same immutable source snapshot.
    assert installation.plan_update("1.2.3").setup.content == planned.setup.content
    apply_client_setup([planned.setup])
    assert read_client_installations([client], home=tmp_path)[0].version == "1.2.3"


def test_update_checks_from_development_build_and_rejects_intervening_config_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("flameox.cli.__version__", "1.2.3+local")
    plans = plan_client_setup([SetupClient.CURSOR], [], home=tmp_path)
    apply_client_setup(plans)
    config = plans[0].path

    def lookup() -> str:
        config.unlink()
        return "9.8.7"

    monkeypatch.setattr("flameox.cli.latest_release_version", lookup)
    monkeypatch.setattr("flameox.cli.prepare_updated_releases", lambda *_args: None)
    result = CliRunner().invoke(app, ["update", "--client", "cursor", "--json"])
    assert result.exit_code == 2, result.output
    assert "configuration changed" in result.output
    assert "Traceback" not in result.output
    assert not config.exists()


@settings(max_examples=12, deadline=None)
@given(excess=st.integers(_BODY_LENGTH - 2**20, 2**20))
@example(excess=-1)
@example(excess=0)
@example(excess=1)
@example(excess=2**20)
def test_release_check_bounds_metadata_bytes(excess: int) -> None:
    limit = 1024 * 1024
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        io.BytesIO(_RELEASE_RESPONSE_BODY.ljust(limit + excess)) as response,
    ):
        monkeypatch.setattr(
            "flameox.updates.urlopen", lambda *_args, **_kwargs: nullcontext(response)
        )
        if excess <= 0:
            assert latest_release_version() == "1.2.3"
        else:
            with pytest.raises(SetupFailure, match="size limit"):
                latest_release_version()
        assert response.tell() <= limit + 1


@pytest.mark.parametrize(
    "edited",
    [
        "invalid JSON",
        "{}",
        "wrong pin",
        pytest.param({"UV_CACHE_DIR": "cache", "EXTRA": "value"}, id="added-key"),
        pytest.param({"UV_CACHE_DIR": "other"}, id="changed-value"),
        pytest.param({}, id="removed-key"),
        pytest.param({"UV_CACHE_DIR": "cache"}, id="same-environment"),
    ],
)
def test_update_verifies_the_edited_registration_before_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str | dict[str, str]
) -> None:
    clients = [SetupClient.CODEX, SetupClient.CURSOR]
    installed = plan_client_setup(clients, [], home=tmp_path)
    apply_client_setup(installed)
    cursor = SetupClient.CURSOR.config_path(tmp_path)
    document = json.loads(cursor.read_text())
    environment = {"UV_CACHE_DIR": "cache"}
    document["mcpServers"]["flameox"]["env"] = environment
    cursor.write_text(json.dumps(document))
    originals = {plan.path: plan.path.read_bytes() for plan in installed}

    first, second = plan_client_update(clients, "1.2.3", home=tmp_path)
    if isinstance(edited, dict):
        document = json.loads(second.setup.content)
        document["mcpServers"]["flameox"]["env"] = edited
        content = json.dumps(document)
    elif edited == "wrong pin":
        content = second.setup.content.replace("==1.2.3", "==1.2.4")
    else:
        content = edited
    plans = [first, replace(second, setup=replace(second.setup, content=content))]
    verified: list[tuple[str, dict[str, str]]] = []

    def verify(requirement: str, *, environment: dict[str, str], timeout_seconds: float) -> None:
        verified.append((requirement, environment))

    monkeypatch.setattr("flameox.installation._verify_release", verify)
    if edited == environment:
        prepare_updated_releases(plans, 10)
        assert len(verified) == 2
        assert ("flameox==1.2.3", {}) in verified
        assert ("flameox==1.2.3", environment) in verified
    else:
        with pytest.raises(SetupFailure):
            prepare_updated_releases(plans, 10)
        assert verified == []
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize("source", ["client", "inherited"])
@pytest.mark.parametrize("client", [SetupClient.CURSOR, SetupClient.OPENCODE])
def test_update_rejects_unforwardable_index_credentials_without_disclosing_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, client: SetupClient
) -> None:
    plans = plan_client_setup([client], [], home=tmp_path)
    apply_client_setup(plans)
    if source == "client":
        document = json.loads(plans[0].path.read_text())
        environment_key = "environment" if client is SetupClient.OPENCODE else "env"
        document[client.server_section]["flameox"][environment_key] = {
            "UV_INDEX_PRIVATE_PASSWORD": "PRIVATE-VALUE"
        }
        plans[0].path.write_text(json.dumps(document))
    else:
        monkeypatch.setenv("UV_INDEX_PRIVATE_PASSWORD", "PRIVATE-VALUE")
    planned = plan_client_update([client], "1.2.3", home=tmp_path)
    original = plans[0].path.read_text()
    with pytest.raises(SetupFailure, match="UV_INDEX_PRIVATE_PASSWORD") as failure:
        prepare_updated_releases(planned, 10)
    assert "PRIVATE-VALUE" not in str(failure.value)
    assert plans[0].path.read_text() == original


def test_update_reports_partial_publication_if_later_file_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from flameox.atomic import PublicationDirectory, atomic_write_text

    monkeypatch.setenv("HOME", str(tmp_path))
    plans = plan_client_setup([SetupClient.CURSOR, SetupClient.CODEX], [], home=tmp_path)
    apply_client_setup(plans)
    original_codex = plans[-1].path.read_text()
    monkeypatch.setattr("flameox.cli.prepare_updated_releases", lambda *_args: None)

    monkeypatch.setattr(
        "flameox.cli.latest_release_version", lambda: pytest.fail("explicit release contacted PyPI")
    )

    def fail_codex(
        path: Path,
        content: str,
        *,
        replace_existing: bool,
        before_publish: Callable[[], None],
        publication: PublicationDirectory,
    ) -> None:
        if path == plans[-1].path:
            raise OSError("disk write failed")
        atomic_write_text(
            path,
            content,
            replace_existing=replace_existing,
            before_publish=before_publish,
            publication=publication,
        )

    monkeypatch.setattr("flameox.setup.atomic_write_text", fail_codex)
    result = CliRunner().invoke(app, ["update", "--version", "9.8.7"])
    assert result.exit_code == 2, result.output
    assert "restart" in result.output
    assert "reconnect" in result.output
    assert "==9.8.7" in plans[0].path.read_text()
    assert plans[-1].path.read_text() == original_codex
