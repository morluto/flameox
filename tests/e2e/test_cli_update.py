from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tomlkit

from flameox import __version__
from flameox.setup import (
    SetupClient,
    apply_client_setup,
    plan_client_setup,
    read_client_installations,
)

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.process,
    pytest.mark.skipif(os.name != "posix", reason="Test uvx shim uses a POSIX executable script"),
]


@pytest.mark.parametrize(
    ("second_client", "cursor_providers", "failure"),
    [
        (SetupClient.OPENCODE, ["py-spy"], None),
        (SetupClient.CODEX, [], None),
        *(
            (SetupClient.CODEX, [], failure)
            for failure in (
                "invalid_environment",
                "edited_configuration",
                "resolver",
                "version",
                "extras",
                "extras_object",
                "catalog",
                "unnamed_tool",
                "timeout",
                "output",
            )
        ),
    ],
)
def test_installed_update_verifies_every_environment_before_switching_client_pins(
    tmp_path: Path, failure: str | None, second_client: SetupClient, cursor_providers: list[str]
) -> None:
    cli = Path(sys.executable).with_name("flameox")
    plans = plan_client_setup([SetupClient.CURSOR], cursor_providers, home=tmp_path)
    plans += plan_client_setup([second_client], ["memray"], home=tmp_path)
    apply_client_setup(plans)
    apply_client_setup(
        [
            installation.plan_update(
                "0.1.0" if installation.client is SetupClient.CURSOR else f"{__version__}.post1"
            ).setup
            for installation in read_client_installations(
                [SetupClient.CURSOR, second_client], home=tmp_path
            )
        ]
    )
    for setup_plan in plans:
        if setup_plan.client is SetupClient.CODEX:
            document = tomlkit.parse(setup_plan.path.read_text())
            entry = document["mcp_servers"]["flameox"]
        else:
            document = json.loads(setup_plan.path.read_text())
            entry = document[setup_plan.client.server_section]["flameox"]
        environment_key = "environment" if setup_plan.client is SetupClient.OPENCODE else "env"
        if setup_plan.client == second_client and failure is None:
            argv = entry["command"] if second_client is SetupClient.OPENCODE else entry["args"]
            index = argv.index("--from") + 1
            argv[index] = argv[index].replace("[memory]", "[MeMoRy]")
        entry[environment_key] = {
            "UV_DEFAULT_INDEX": f"https://{setup_plan.client.value}.example.invalid/simple",
            "UV_CACHE_DIR": str(tmp_path / f"cache-{setup_plan.client.value}"),
        }
        if setup_plan.client == second_client and failure == "invalid_environment":
            entry[environment_key]["PRIVATE_SETTING"] = "private-value\x00"
        setup_plan.path.write_text(
            tomlkit.dumps(document)
            if setup_plan.client is SetupClient.CODEX
            else json.dumps(document)
        )
    originals = {plan.path: plan.path.read_text() for plan in plans}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "prepared.jsonl"
    second_config = second_client.config_path(tmp_path)
    user_edit = "\n# user's edit during verification\n"
    uvx = bin_dir / "uvx"
    uvx.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert args[:2] == ['--no-config', '--no-sources']\n"
        "requirement = args[args.index('--from') + 1]\n"
        f"with Path({str(record)!r}).open('a') as stream:\n"
        "    stream.write(json.dumps({'args': args, 'index': os.getenv('UV_DEFAULT_INDEX'), "
        "'cache': os.getenv('UV_CACHE_DIR')}) + '\\n')\n"
        f"failure = {failure!r}\n"
        "if '[memory]' in requirement:\n"
        "    if failure == 'edited_configuration' and args[-1] == 'inspect':\n"
        f"        with Path({str(second_config)!r}).open('a') as config:\n"
        f"            config.write({user_edit!r})\n"
        "    if failure == 'resolver':\n"
        f"        assert Path({str(plans[0].path)!r}).read_text() == {originals[plans[0].path]!r}\n"
        f"        assert Path({str(second_config)!r}).read_text() == {originals[second_config]!r}\n"
        "        print('resolver diagnostic', file=sys.stderr)\n"
        "        sys.exit(23)\n"
        "    if failure == 'timeout':\n"
        "        time.sleep(30)\n"
        "    if failure == 'output':\n"
        "        sys.stdout.buffer.write(b'x' * (2 * 1024 * 1024))\n"
        "        sys.exit(0)\n"
        "    if failure in ('version', 'extras', 'extras_object') and args[-2] == '-c':\n"
        f"        version = {__version__!r} + ('+local' if failure == 'version' else '')\n"
        "        extras = {'memory': False} if failure == 'extras_object' else []\n"
        "        if failure == 'version': extras = ['memory']\n"
        "        print(json.dumps({'version': version, 'extras': extras}))\n"
        "        sys.exit(0)\n"
        "    if failure in ('catalog','unnamed_tool') and args[-1] == 'inspect':\n"
        "        print(json.dumps({'tools': [] if failure == 'catalog' else [None]}))\n"
        "        sys.exit(0)\n"
        "offset = args.index('--from') + 2\n"
        "forwarded = args[offset + 1:]\n"
        "if args[offset] == 'python':\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *forwarded])\n"
        f"os.execv({str(cli)!r}, [{str(cli)!r}, *forwarded])\n"
    )
    uvx.chmod(0o700)
    environment = {
        **os.environ,
        "HOME": str(tmp_path),
        "PATH": str(bin_dir) + os.pathsep + os.environ.get("PATH", ""),
        "FLAMEOX_DATA_DIR": str(tmp_path / "evidence"),
        "NO_COLOR": "1",
    }
    target_version = __version__ if failure else f"{__version__}.0"
    command = [str(cli), "update", "--version", target_version, "--json"]
    if failure == "timeout":
        command += ["--timeout-seconds", "2"]
    completed = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=20, check=False
    )
    if failure:
        assert completed.returncode == 2, completed.stdout + completed.stderr
        expected_files = originals.copy()
        if failure == "edited_configuration":
            expected_files[second_config] += user_edit
            assert "configuration changed" in completed.stderr
        assert {path: path.read_text() for path in originals} == expected_files
        assert "Traceback" not in completed.stderr
        if failure == "invalid_environment":
            assert "Invalid Flameox environment" in completed.stderr
            assert "private-value" not in completed.stderr
            assert not record.exists()
        if failure == "resolver":
            assert "resolver diagnostic" in completed.stderr
    else:
        assert completed.returncode == 0, completed.stderr
        payload = json.loads(completed.stdout)
        assert payload["restart_required"] is True
        assert {client["status"] for client in payload["clients"]} == {"updated"}
        assert all(f"=={target_version}" in path.read_text() for path in originals)
        prepared = [json.loads(line) for line in record.read_text().splitlines()]
        assert len(prepared) == 4
        assert {item["args"][item["args"].index("--from") + 1].lower() for item in prepared} == {
            f"flameox{'[cpu]' if cursor_providers else ''}=={target_version}",
            f"flameox[memory]=={target_version}",
        }
        assert {item["index"] for item in prepared} == {
            "https://cursor.example.invalid/simple",
            f"https://{second_client.value}.example.invalid/simple",
        }
        assert {item["cache"] for item in prepared} == {
            str(tmp_path / "cache-cursor"),
            str(tmp_path / f"cache-{second_client.value}"),
        }
        current = subprocess.run(
            command, env=environment, capture_output=True, text=True, timeout=10, check=False
        )
        assert current.returncode == 0, current.stderr
        assert json.loads(current.stdout)["restart_required"] is False
        assert len(record.read_text().splitlines()) == 4
    assert not SetupClient.CLAUDE.config_path(tmp_path).exists()
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize("source", ["argument", "registration"])
@pytest.mark.parametrize("excess", [0, 1])
def test_update_validates_release_numbers_at_the_interpreter_digit_limit(
    tmp_path: Path, source: str, excess: int
) -> None:
    (plan,) = apply_client_setup(plan_client_setup([SetupClient.CURSOR], [], home=tmp_path))
    long_version = "1." + "9" * (640 + excess)
    selected_version = long_version if source == "argument" else "1.2.3"
    if source == "registration":
        document = json.loads(plan.path.read_text())
        args = document["mcpServers"]["flameox"]["args"]
        args[args.index("--from") + 1] = f"flameox=={long_version}"
        plan.path.write_text(json.dumps(document))
    original = plan.path.read_bytes()
    command = [
        str(Path(sys.executable).with_name("flameox")),
        "update",
        "--client",
        "cursor",
        "--check",
        "--json",
        "--version",
        selected_version,
    ]
    completed = subprocess.run(
        command,
        env={**os.environ, "HOME": str(tmp_path), "PYTHONINTMAXSTRDIGITS": "640", "NO_COLOR": "1"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if excess:
        assert completed.returncode == 2, completed.stdout + completed.stderr
        expected = (
            "Invalid Flameox release version"
            if source == "argument"
            else "Unrecognized Flameox launcher"
        )
        assert expected in completed.stderr
        assert "Traceback" not in completed.stderr
    else:
        assert completed.returncode == 0, completed.stderr
        payload = json.loads(completed.stdout)
        assert payload["target_version"] == selected_version
        assert payload["restart_required"] is False
        if source == "registration":
            assert payload["clients"][0]["previous_version"] == long_version
    assert plan.path.read_bytes() == original
