from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mcp import Client, StdioServerParameters
from mcp.client.session import ClientSession
from mcp.client.stdio import stdio_client
from mcp_types import TextContent

from flameox import __version__
from flameox.mcp.server import FlameoxServer
from flameox.providers.environment import ProviderActivation, active_provider_status
from flameox.providers.preparation import PY_SPY_VERSION


def _install_metadata(root: Path, name: str, version: str | None, fields: list[str]) -> None:
    info = root / f"{name}-0.dist-info"
    info.mkdir()
    headers = ["Metadata-Version: 2.3", f"Name: {name}"]
    if version is not None:
        headers.append(f"Version: {version}")
    (info / "METADATA").write_text("\n".join([*headers, *fields, ""]))


@pytest.mark.parametrize(
    ("version", "advertised", "dependency", "expected"),
    [
        ("1.2.3.0", True, "1.0", ProviderActivation.READY),
        ("1.2.3.0", True, "0.1", ProviderActivation.RESTART_REQUIRED),
        ("1.2.3.0", True, None, ProviderActivation.RESTART_REQUIRED),
        ("1.2.3.0", False, None, ProviderActivation.UNKNOWN),
        ("1.2.3.0", False, "1.0", ProviderActivation.UNKNOWN),
        ("0", True, "1.0", ProviderActivation.UNKNOWN),
        (None, True, "1.0", ProviderActivation.UNKNOWN),
        ("0", False, "1.0", ProviderActivation.UNKNOWN),
        ("0", True, None, ProviderActivation.UNKNOWN),
        (None, True, None, ProviderActivation.UNKNOWN),
    ],
)
def test_active_environment_requires_the_release_extra_and_matching_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: str | None,
    advertised: bool,
    dependency: str | None,
    expected: ProviderActivation,
) -> None:
    fields = ["Requires-Dist: flameox-test-dep>=1"]
    if advertised:
        fields.append("Provides-Extra: memory")
    monkeypatch.setattr("flameox.providers.environment.__version__", "1.2.3")
    _install_metadata(tmp_path, "flameox", version, fields)
    if dependency:
        _install_metadata(tmp_path, "flameox_test_dep", dependency, [])
    monkeypatch.syspath_prepend(str(tmp_path))
    assert active_provider_status(["memray"]) == expected


_OVERSIZED_RELEASE_COMPONENT = "1." + "9" * (sys.int_info.str_digits_check_threshold + 1)


@given(
    versions=st.lists(
        st.sampled_from(
            [None, "", "bad", _OVERSIZED_RELEASE_COMPONENT, "bad-requirement", "0", "1"]
        ),
        min_size=1,
        max_size=3,
    ),
    constrained=st.booleans(),
)
@example(versions=[""], constrained=False)
@example(versions=["bad"], constrained=False)
@example(versions=["bad"], constrained=True)
@example(versions=["bad", None], constrained=True)
@example(versions=[_OVERSIZED_RELEASE_COMPONENT, None], constrained=True)
@example(versions=[_OVERSIZED_RELEASE_COMPONENT, "0"], constrained=True)
@example(versions=["bad-requirement", None], constrained=True)
def test_active_dependencies_distinguish_invalid_metadata_from_a_known_mismatch(
    versions: list[str | None], constrained: bool
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        fields = ["Provides-Extra: memory"]
        for i, version in enumerate(versions):
            name = f"flameox_audit_dep{i}"
            if version == "bad-requirement":
                fields.append(f"Requires-Dist: {name}>=unusable")
                continue
            fields.append(f"Requires-Dist: {name}{'>=1' if constrained else ''}; extra == 'memory'")
            if version is not None:
                _install_metadata(root, name, version or None, [])
        _install_metadata(root, "flameox", __version__, fields)
        patch.syspath_prepend(directory)
        prior_limit = sys.get_int_max_str_digits()
        try:
            sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
            observed = active_provider_status(["memray"])
        finally:
            sys.set_int_max_str_digits(prior_limit)
    if None in versions or (constrained and "0" in versions):
        assert observed is ProviderActivation.RESTART_REQUIRED
    elif {"", "bad", _OVERSIZED_RELEASE_COMPONENT, "bad-requirement"}.intersection(versions):
        assert observed is ProviderActivation.UNKNOWN
    else:
        assert observed is ProviderActivation.READY


@pytest.mark.e2e
@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX launcher fixture")
@pytest.mark.parametrize(
    ("advertises_extra", "unusable_dependency", "initial_status", "necessity"),
    [
        (True, False, "restart_required", "required"),
        (False, False, "unknown", "conditional"),
        (True, True, "restart_required", "required"),
    ],
)
def test_stdio_reconnect_preserves_server_limits_and_activates_prepared_dependencies(
    tmp_path: Path,
    advertises_extra: bool,
    unusable_dependency: bool,
    initial_status: str,
    necessity: str,
) -> None:
    initial, prepared = tmp_path / "initial", tmp_path / "prepared"
    initial.mkdir()
    prepared.mkdir()
    requirements = ["Provides-Extra: memory", "Requires-Dist: flameox-reconnect-dep>=1"]
    active_requirements = requirements.copy() if advertises_extra else []
    if unusable_dependency:
        active_requirements.insert(0, "Requires-Dist: flameox-unusable-dep>=1")
        _install_metadata(initial, "flameox_unusable_dep", _OVERSIZED_RELEASE_COMPONENT, [])
    _install_metadata(initial, "flameox", __version__, active_requirements)
    _install_metadata(prepared, "flameox", __version__, requirements)
    _install_metadata(prepared, "flameox_reconnect_dep", "1", [])
    artifact = tmp_path / "rows.json"
    artifact.write_text("[1, 2, 3]")
    limits = {"max_rows": 2, "max_input_files": 7, "max_output_bytes": 32 * 1024**2}
    cli = Path(sys.executable).with_name("flameox")
    uvx = tmp_path / "uvx"
    uvx.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"assert 'flameox[memory]=={__version__}' in sys.argv\n"
        "if 'serve' in sys.argv:\n"
        f"    os.environ['PYTHONPATH'] = {str(prepared)!r}\n"
        "    args = sys.argv[sys.argv.index('flameox') + 1:]\n"
        f"    os.execv({str(cli)!r}, ['flameox', *args])\n"
        "assert sys.argv[-1] == '--version'\n"
        f"print({__version__!r})\n"
    )
    uvx.chmod(0o755)

    async def exercise() -> None:
        params = StdioServerParameters(
            command=str(cli),
            args=["mcp", "serve", "--limits", json.dumps(limits)],
            cwd=tmp_path,
            env={
                "PATH": str(tmp_path) + os.pathsep + os.environ.get("PATH", ""),
                "PYTHONPATH": str(initial),
                "PYTHONINTMAXSTRDIGITS": str(sys.int_info.str_digits_check_threshold),
                "FLAMEOX_DATA_DIR": str(tmp_path / "store"),
            },
        )
        async with stdio_client(params) as streams, ClientSession(*streams) as session:
            await session.initialize()
            preview_args = {"sources": [{"path": str(artifact)}]}
            first = await session.call_tool("preview_artifact", preview_args)
            assert not first.is_error
            previous_limits = first.structured_content["next_page"]["arguments"]["limits"]
            assert limits.items() <= previous_limits.items()
            result = await session.call_tool("prepare_providers", {"provider_ids": ["memray"]})
            await session.validate_tool_result("prepare_providers", result)
            assert not result.is_error
            value = result.structured_content
            assert value["activation_status"] == initial_status
            action = value["next_action"]
            assert action["kind"] == "reconnect_mcp"
            assert action["necessity"] == necessity
            assert action["launcher"] == value["launcher"]

        launcher = action["launcher"]
        reconnected = StdioServerParameters(
            command=launcher["command"], args=launcher["args"], env=params.env, cwd=params.cwd
        )
        async with stdio_client(reconnected) as streams, ClientSession(*streams) as session:
            await session.initialize()
            ready = await session.call_tool("prepare_providers", {"provider_ids": ["memray"]})
            await session.validate_tool_result("prepare_providers", ready)
            assert ready.structured_content["activation_status"] == "ready"
            assert ready.structured_content["next_action"] is None
            resumed = await session.call_tool("preview_artifact", preview_args)
            await session.validate_tool_result("preview_artifact", resumed)
            assert resumed.structured_content["blocks"] == first.structured_content["blocks"]
            assert resumed.structured_content["next_page"]["arguments"]["limits"] == previous_limits

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
@settings(max_examples=3, deadline=None)
@given(suffix=st.text(alphabet="abcdef", min_size=1, max_size=16))
@example(suffix="abcdefgh")
def test_preparation_detects_collector_replaced_during_version_check(suffix: str) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        _verify_replaced_collector(Path(directory), patch, suffix)


def _verify_replaced_collector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    interpreter = sys.executable
    (tmp_path / "python").symlink_to(interpreter)
    monkeypatch.setattr("flameox.providers.preparation.sys.executable", str(tmp_path / "python"))
    collector = tmp_path / "py-spy"
    collector.write_text(
        f"#!{interpreter}\nfrom pathlib import Path\n"
        "import os\npath = Path(__file__)\nbefore = path.stat()\n"
        f"path.write_text(path.read_text().replace('X'*8, '{suffix}'))\n"
        "os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))\n"
        "# XXXXXXXX\n"
        f"print('py-spy {PY_SPY_VERSION}')\n"
    )
    collector.chmod(0o755)

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool("prepare_providers", {"provider_ids": ["py-spy"]})
            assert result.is_error
            assert result.structured_content["code"] == "SETUP_FAILURE"
            assert "changed" in result.structured_content["message"]

    anyio.run(exercise)


# Keep public host IDs independent of the registry under test.
_HOST_TOOLS = (
    "compute-sanitizer",
    "nsight-compute",
    "nsight-systems",
    "nvbench",
    "perf",
    "rocprofv3",
    "triton",
    "xctrace",
)


@pytest.mark.integration
@settings(max_examples=6, deadline=None)
@given(providers=st.lists(st.sampled_from(_HOST_TOOLS), min_size=1, max_size=16))
@example(providers=["xctrace"])
@example(providers=[*_HOST_TOOLS, *reversed(_HOST_TOOLS)])
def test_host_provider_preparation_reports_requirements_without_installing(
    providers: list[str],
) -> None:
    async def exercise(tmp_path: Path) -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            result = await client.call_tool("prepare_providers", {"provider_ids": providers})
            assert not result.is_error
            value = result.structured_content
            inline = result.content[0]
            assert isinstance(inline, TextContent)
            assert json.loads(inline.text) == value
            assert value["preparation"]["status"] == "not_applicable"
            assert value["prepared_managed_providers"] == []
            requirements = value["external_requirements"]
            assert [item["provider_id"] for item in requirements] == list(dict.fromkeys(providers))
            guidance = {item["provider_id"]: item["guidance"] for item in requirements}
            assert all(line.strip() for line in guidance.values())
            if "xctrace" in guidance:
                assert "Xcode" in guidance["xctrace"]
            assert value["next_action"] is None

    with TemporaryDirectory() as directory:
        anyio.run(exercise, Path(directory))
        assert not (Path(directory) / "store").exists()


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixtures")
def test_prepare_activates_verified_collector_for_the_live_session_and_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    interpreter = sys.executable
    server = tmp_path / "server"
    server.mkdir()
    server_python = server / "python"
    server_python.symlink_to(interpreter)
    monkeypatch.setattr("flameox.providers.preparation.sys.executable", str(server_python))

    collector = tmp_path / "py-spy"
    collector.write_text(f"#!{interpreter}\nprint('py-spy {PY_SPY_VERSION}')\n")
    collector.chmod(0o755)
    receipt = json.dumps({"version": PY_SPY_VERSION, "executable": str(collector)})
    invocations = tmp_path / "uvx-invocations"
    environment_records = tmp_path / "installer-environments"
    uvx = tmp_path / "uvx"
    uvx.write_text(
        f"#!{interpreter}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(invocations)!r}).open('a').write('called\\n')\n"
        f"with Path({str(environment_records)!r}).open('a') as output: "
        "output.write(json.dumps(dict(os.environ)) + '\\n')\n"
        "if sys.argv[-1:] == ['--version']:\n"
        "    raise SystemExit(7)\n"
        f"print({receipt!r})\n"
    )
    uvx.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("UV_NO_CONFIG", "1")
    monkeypatch.setenv("PYTHONPATH", "/untrusted-import-path")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-forward")
    monkeypatch.setattr(
        "flameox.providers.preparation.active_provider_status", lambda _: ProviderActivation.UNKNOWN
    )

    async def exercise() -> None:
        async with Client(FlameoxServer(evidence_directory=tmp_path / "store")) as client:
            rejected = await client.call_tool(
                "prepare_providers", {"provider_ids": ["py-spy", "memray"]}
            )
            assert rejected.is_error
            assert rejected.structured_content["code"] == "SETUP_FAILURE"

            unavailable = await client.call_tool(
                "capture_and_rank_cpu_hotspots",
                {
                    "target": {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path)},
                    "provider": {"kind": "py-spy"},
                },
            )
            assert not unavailable.is_error
            assert unavailable.structured_content["status"] == "retryable"
            assert unavailable.structured_content["code"] == "UNAVAILABLE_CAPABILITY"

            prepared = await client.call_tool("prepare_providers", {"provider_ids": ["py-spy"]})
            assert not prepared.is_error
            value = prepared.structured_content
            assert value["activation_status"] == "ready"
            assert value["next_action"] is None
            assert value["prepared_managed_providers"] == ["py-spy"]
            assert len(invocations.read_text().splitlines()) == 3
            environments = [
                json.loads(line) for line in environment_records.read_text().splitlines()
            ]
            assert all(item.get("UV_OFFLINE") == "1" for item in environments)
            assert all(item.get("UV_NO_CONFIG") == "1" for item in environments)
            assert all("PYTHONPATH" not in item for item in environments)
            assert all("UNRELATED_SECRET" not in item for item in environments)

            repeated = await client.call_tool("prepare_providers", {"provider_ids": ["py-spy"]})
            assert not repeated.is_error
            assert len(invocations.read_text().splitlines()) == 3

            collector.write_text(collector.read_text() + "# changed\n")
            failed = await client.call_tool(
                "capture_and_rank_cpu_hotspots",
                {
                    "target": {"argv": [sys.executable, "-c", "pass"], "cwd": str(tmp_path)},
                    "provider": {"kind": "py-spy"},
                },
            )
            assert not failed.is_error
            assert failed.structured_content["status"] == "retryable"
            assert failed.structured_content["code"] == "UNAVAILABLE_CAPABILITY"
            assert failed.structured_content["next_action"]["tool"] == "prepare_providers"

    anyio.run(exercise)


@pytest.mark.integration
@pytest.mark.process
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixtures")
@pytest.mark.parametrize(
    ("provider", "failure"),
    [
        ("py-spy", "deep_receipt"),
        ("py-spy", "duplicate_version"),
        ("py-spy", "collector_version"),
        ("py-spy", "adjacent_version"),
        ("memray", "server_version"),
        ("memray", "other_release"),
    ],
)
def test_preparation_rejects_unverified_native_responses_without_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, failure: str
) -> None:
    interpreter = sys.executable
    server = tmp_path / "server"
    server.mkdir()
    server_python = server / "python"
    server_python.symlink_to(interpreter)
    monkeypatch.setattr("flameox.providers.preparation.sys.executable", str(server_python))
    collector = server / "py-spy" if failure == "adjacent_version" else tmp_path / "collector"
    collector.write_text(f"#!{interpreter}\nimport sys\nsys.stdout.buffer.write(b'\\xff')\n")
    collector.chmod(0o755)
    if failure == "duplicate_version":
        collector.write_text(f"#!{interpreter}\nprint('py-spy {PY_SPY_VERSION}')\n")
        payload = (
            '{"version":"0","version":'
            + json.dumps(PY_SPY_VERSION)
            + ',"executable":'
            + json.dumps(str(collector))
            + "}"
        ).encode()
    elif failure == "server_version":
        payload = b"\xff"
    elif failure == "other_release":
        payload = b"999!0"
    elif failure == "collector_version":
        payload = json.dumps({"version": PY_SPY_VERSION, "executable": str(collector)}).encode()
    else:
        payload = ("[" * 10_000 + "0" + "]" * 10_000).encode()
    uvx = tmp_path / "uvx"
    uvx.write_text(f"#!{interpreter}\nimport sys\nsys.stdout.buffer.write({payload!r})\n")
    uvx.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setattr(
        "flameox.providers.preparation.active_provider_status", lambda _: ProviderActivation.UNKNOWN
    )

    async def exercise() -> None:
        async with Client(
            FlameoxServer(evidence_directory=tmp_path / "store"), raise_exceptions=True
        ) as client:
            result = await client.call_tool(
                "prepare_providers",
                {"provider_ids": [provider]},
            )
            assert result.is_error
            assert result.structured_content["code"] == "SETUP_FAILURE"

    anyio.run(exercise)
