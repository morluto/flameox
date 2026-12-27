from __future__ import annotations

import errno
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from click import unstyle
from hypothesis import example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from flameox import __version__
from flameox.cli import app
from flameox.mcp.descriptions import SERVER_INSTRUCTIONS

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def isolated_data_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLAMEOX_DATA_DIR", str(tmp_path / "flameox-data"))


@pytest.mark.parametrize("setting", ["", "relative/path", "absolute"])
def test_platform_data_root_resolves_outside_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    from flameox.paths import default_data_directory

    monkeypatch.delenv("FLAMEOX_DATA_DIR", raising=False)
    home = Path.home()
    if os.name == "nt":
        variable, fallback = "LOCALAPPDATA", home / "AppData" / "Local"
    else:
        monkeypatch.setattr(sys, "platform", "linux")
        variable, fallback = "XDG_DATA_HOME", home / ".local" / "share"
    monkeypatch.chdir(tmp_path)
    selected = tmp_path / "chosen"
    monkeypatch.setenv(variable, str(selected) if setting == "absolute" else setting)
    assert default_data_directory() == (selected if setting == "absolute" else fallback) / "flameox"


def test_mcp_inspect_exposes_flat_named_tool_discovery() -> None:
    runner = CliRunner()
    summary = runner.invoke(app, ["mcp", "inspect"])
    exact = runner.invoke(app, ["mcp", "inspect", "--tool", "capture_and_rank_cpu_hotspots"])

    assert summary.exit_code == 0, summary.output
    catalog = json.loads(summary.output)
    full = runner.invoke(app, ["mcp", "inspect", "--full"])
    assert full.exit_code == 0, full.output
    assert exact.exit_code == 0, exact.output
    detail, complete = json.loads(exact.output), json.loads(full.output)
    for projection in (catalog, complete, detail):
        assert projection["instructions"] == SERVER_INSTRUCTIONS
    schemas = {item["name"]: item["input_schema"] for item in complete["tools"]}
    summaries = {item["name"]: item for item in catalog["tools"]}
    assert catalog["tool_count"] == len(schemas) == len(summaries)
    for name, schema in schemas.items():
        assert summaries[name]["required_inputs"] == schema.get("required", [])
        assert summaries[name]["description"].strip()
        assert "input_schema" not in summaries[name]
        assert "request" not in schema["properties"]
    for op in catalog["operations"]:
        sources = schemas[op["operation"]]["properties"]["sources"]
        assert sources["minItems"] == op["minimum_sources"]
        assert sources["maxItems"] == op["maximum_sources"]
        assert op["capture_supported"] == (op["capture_tool"] in schemas)
        if op["capture_supported"]:
            props = schemas[op["capture_tool"]]["properties"]
            assert op["experiment_supported"] == ("experiment" in props)
            assert set(op["capture_providers"]) == set(
                props["provider"]["discriminator"]["mapping"]
            )
    tool = summaries["capture_and_rank_cpu_hotspots"]
    assert tool["required_inputs"] == ["target", "provider"]

    schema = detail["tools"][0]["input_schema"]
    assert schema == schemas[tool["name"]]
    assert "metric" in schema["properties"]
    assert "request" not in schema["properties"]
    assert set(schema["properties"]["provider"]["discriminator"]["mapping"]) == {
        "py-spy",
        "perf",
        "node-cpu-profile",
    }


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("analyze", "--arguments"),
        ("analyze", "--limits"),
        ("capture", "--analysis-arguments"),
        ("capture", "--capture-arguments"),
        ("capture", "--experiment"),
        ("capture", "--limits"),
        ("capture", "--workload-budget"),
    ],
)
@settings(max_examples=5, deadline=None)
@given(
    suffix=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8),
    nesting=st.integers(0, 4),
    escaped=st.booleans(),
)
@example(suffix="offset", nesting=0, escaped=False)
@example(suffix="key", nesting=2, escaped=True)
def test_cli_rejects_repeated_json_members_in_the_same_object(
    command: str, option: str, suffix: str, nesting: int, escaped: bool
) -> None:
    key = json.dumps(f"private_{suffix}")
    other_spelling = rf'"\u0070rivate_{suffix}"' if escaped else key
    repeated = f'{{{key}:"private-option-value",{other_spelling}:2}}'
    for _ in range(nesting):
        repeated = f'{{"nested":[{repeated}]}}'
    separate = f'{{"unexpected":[{{{key}:1}},{{{other_spelling}:2}}]}}'

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        artifact = root / "input.txt"
        artifact.write_text("one\n")
        marker = root / "executed"
        if command == "analyze":
            arguments = [command, "preview_artifact", str(artifact)]
            workload = []
        else:
            arguments = [command, "--provider", "direct", "--cwd", str(root)]
            workload = [
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            ]

        runner = CliRunner()
        denied = runner.invoke(app, [*arguments, option, repeated, *workload])
        assert denied.exit_code == 2, denied.output
        diagnostic = unstyle(denied.stderr)
        assert option in diagnostic
        assert "keys must be unique" in diagnostic
        assert "private-option-value" not in diagnostic

        parsed = runner.invoke(app, [*arguments, option, separate, *workload])
        assert parsed.exit_code == 1, parsed.output
        assert json.loads(parsed.stderr)["code"] == "INVALID_INPUT"
        assert not marker.exists()


@pytest.mark.parametrize("spelling", ["conflicting-options", "relative", "home", "named-home"])
@settings(max_examples=8, deadline=None)
@given(parts=st.lists(st.text(alphabet="abc012 ", min_size=1, max_size=7), min_size=1, max_size=4))
@example(parts=["with space", "nested"])
def test_capture_rejects_invalid_destinations_before_running_target(
    spelling: str, parts: list[str]
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as environment:
        root = Path(directory).resolve()
        store = root / "primary"
        environment.setenv("FLAMEOX_DATA_DIR", str(store))
        environment.setenv("HOME", str(root))
        suffix = Path(*(f"part-{part}-x" for part in parts))
        destination = root / suffix
        destination.parent.mkdir(parents=True, exist_ok=True)
        marker = root / "executed"
        options = {
            "conflicting-options": ["--preserve", "--rescue-to", str(destination)],
            "relative": ["--rescue-to", str(suffix)],
            "home": ["--rescue-to", str(Path("~") / suffix)],
            "named-home": ["--rescue-to", str(Path("~flameox-unknown-user") / suffix)],
        }[spelling]
        result = CliRunner().invoke(
            app,
            [
                "capture",
                "--provider",
                "direct",
                "--cwd",
                str(root),
                *options,
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            ],
        )
        assert result.exit_code == 1
        assert json.loads(result.stderr)["code"] == "INVALID_INPUT"
        assert not marker.exists()
        assert not destination.exists()
        assert not store.exists()


@given(
    surrogate=st.characters(min_codepoint=0xD800, max_codepoint=0xDFFF),
    in_name=st.booleans(),
)
@example(surrogate="\udcff", in_name=False)
@example(surrogate="\ud800", in_name=True)
@settings(max_examples=12, deadline=None)
def test_capture_rejects_non_utf8_environment_before_starting(
    surrogate: str, in_name: bool
) -> None:
    name = f"EXAMPLE{surrogate}" if in_name else "EXAMPLE"
    value = "workload" if in_name else f"workload{surrogate}"
    experiment = {
        "cases": [{"name": "baseline", "environment": {name: value}}, {"name": "candidate"}],
        "blocks": 1,
        "seed": 0,
        "metric": "wall_time_ns",
        "estimand": "mean_difference",
        "practical_threshold": 0,
    }
    with TemporaryDirectory() as directory:
        marker = Path(directory) / "executed"
        result = CliRunner().invoke(
            app,
            [
                "capture",
                "--provider",
                "direct",
                "--cwd",
                directory,
                "--experiment",
                json.dumps(experiment),
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).touch()",
            ],
        )
        assert result.exit_code == 1
        failure = json.loads(result.stderr)
        assert failure["code"] == "INVALID_INPUT"
        assert failure["field_path"] == ["cases", 0, "environment"]
        assert not marker.exists()


@given(flags=st.lists(st.sampled_from(["--yes", "--dry-run", "--json"]), unique=True))
@example(flags=["--json"])
def test_setup_requires_an_explicit_client_without_a_tty(flags: list[str]) -> None:
    result = CliRunner().invoke(app, ["setup", *flags])

    assert result.exit_code == 2
    if "--yes" in flags or "--dry-run" in flags:
        assert "requires --client or --all" in unstyle(result.output)
    else:
        assert "No MCP client selected" in result.output
        assert "--client codex --yes" in unstyle(result.output)
    assert not Path(os.environ["FLAMEOX_DATA_DIR"]).exists()


def test_setup_dry_run_describes_install_without_preparing_or_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        "flameox.cli.prepare_providers",
        lambda *_args, **_kwargs: pytest.fail("dry-run prepared providers"),
    )

    result = CliRunner().invoke(
        app,
        ["setup", "--client", "cursor", "--provider", "memray", "--dry-run", "--json"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["dry_run"] is True
    assert payload["plan"][0]["action"] == "create"
    assert f"flameox[memory]=={__version__}" in payload["args"]
    assert not (tmp_path / ".cursor").exists()


@pytest.mark.process
def test_capture_forwards_arguments_verbatim_after_separator(tmp_path: Path) -> None:
    forwarded = ["--provider", "target-owned", "--help", "--preserve", "", "two words", "--"]
    result = CliRunner().invoke(
        app,
        [
            "capture",
            "--provider",
            "direct",
            "--cwd",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            "import json,sys; print(json.dumps(sys.argv[1:]))",
            *forwarded,
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert json.loads(payload["blocks"][1]["rows"][0]["text"]) == forwarded
    assert payload["capture"]["executions"][0]["argv"][3:] == forwarded


@pytest.mark.parametrize("command", [["setup", "--yes"], ["update", "--check"]])
def test_client_configuration_decode_errors_have_a_cli_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    configuration = tmp_path / ".cursor" / "mcp.json"
    configuration.parent.mkdir()
    configuration.write_bytes(b'{"bad":"\xff"}')
    result = CliRunner().invoke(app, [*command, "--client", "cursor"])
    assert result.exit_code == 2
    assert "Could not read" in result.output
    assert configuration.read_bytes() == b'{"bad":"\xff"}'


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(label=st.text(alphabet="ab01é中", min_size=1, max_size=12), seed=st.integers(0, 255))
def test_cli_replay_verifies_only_selected_native_inputs(label: str, seed: int) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        store = root / "store"
        env = {"FLAMEOX_DATA_DIR": str(store)}
        runner = CliRunner()
        workload = [sys.executable, "-c", "import sys; print(sys.argv[1])"]
        lines = {"baseline": f"first-{label}", "candidate": f"second-{label}"}
        oracle_line = f"oracle-{label}"
        design = {
            "cases": [
                {"name": "baseline"},
                {"name": "candidate", "argv": [*workload, lines["candidate"]]},
            ],
            "seed": seed,
            "blocks": 1,
            "metric": "wall_time_ns",
            "estimand": "mean_difference",
            "practical_threshold": 0,
            "semantic_oracle": [*workload, oracle_line],
        }
        captured = runner.invoke(
            app,
            [
                "capture",
                "--provider",
                "direct",
                "--cwd",
                str(root),
                "--console-output",
                "full",
                "--experiment",
                json.dumps(design),
                "--preserve",
                "--",
                *workload,
                lines["baseline"],
            ],
            env=env,
        )
        assert captured.exit_code == 0, captured.output
        capture = json.loads(captured.stdout)
        expected = [lines[item["case"]] for item in capture["capture"]["executions"]]
        evidence_id = capture["preserved"]["evidence_id"]
        bundle = store / "evidence" / "sha256" / evidence_id[:2] / evidence_id

        def payload(line: str) -> Path:
            digest = hashlib.sha256(f"{line}\n".encode()).hexdigest()
            return store / "artifacts" / "sha256" / digest[:2] / digest / "payload"

        replay = [
            "analyze",
            "preview_artifact",
            "--evidence",
            evidence_id,
            "--limits",
            '{"max_rows":1}',
        ]
        for damaged in (bundle / "data" / "analysis.json", payload(oracle_line)):
            original = damaged.read_bytes()
            try:
                damaged.write_bytes(b"damaged")
                inspected = runner.invoke(app, ["evidence", "show", evidence_id], env=env)
                assert inspected.exit_code == 1
                assert json.loads(inspected.stderr)["code"] == "REPOSITORY_CORRUPTION"

                page = runner.invoke(app, replay, env=env)
                assert page.exit_code == 0, page.output
                first = json.loads(page.stdout)
                resumed = runner.invoke(app, first["next_page"]["argv"], env=env)
                assert resumed.exit_code == 0, resumed.output
                second = json.loads(resumed.stdout)
                assert [
                    item["blocks"][1]["rows"][0]["text"] for item in (first, second)
                ] == expected
                assert "next_page" not in second
            finally:
                damaged.write_bytes(original)

        payload(expected[0]).write_bytes(b"damaged")
        rejected = runner.invoke(app, replay, env=env)
        assert rejected.exit_code == 1
        assert json.loads(rejected.stderr)["code"] == "REPOSITORY_CORRUPTION"


@pytest.mark.parametrize("error", [PermissionError, IsADirectoryError, OSError])
def test_cli_replay_source_lookup_failures_are_structured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    from flameox.repository import EvidenceRepository

    def unavailable(self: EvidenceRepository, evidence_id: str) -> object:
        raise error(errno.EACCES, "injected evidence lookup failure", evidence_id)

    monkeypatch.setenv("FLAMEOX_DATA_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(EvidenceRepository, "replay_sources", unavailable)
    result = CliRunner().invoke(app, ["analyze", "preview_artifact", "--evidence", "ev-test"])

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    payload = json.loads(result.stderr)
    assert payload["code"] == "REPOSITORY_IO_FAILURE"
    assert "injected" not in result.stderr


@pytest.mark.process
def test_cli_analyze_without_a_complete_handoff_names_subset_replay(tmp_path: Path) -> None:
    runner = CliRunner()
    captured = runner.invoke(
        app,
        [
            "capture",
            "--provider",
            "observations",
            "--operation",
            "summarize_failures",
            "--cwd",
            str(tmp_path),
            "--console-output",
            "full",
            "--preserve",
            "--",
            sys.executable,
            "-c",
            "print('diagnostic only')",
        ],
    )
    assert captured.exit_code == 1
    capture = json.loads(captured.stdout)
    assert capture["analysis_failure"]["details"]["analysis_source_count"] == 0
    evidence_id = capture["preserved"]["evidence_id"]
    result = runner.invoke(app, ["analyze", "preview_artifact", "--evidence", evidence_id])
    assert result.exit_code == 1
    payload = json.loads(result.stderr)
    assert payload["code"] == "INVALID_INPUT"
    assert payload["message"] == "Evidence has no complete handoff for one analysis request."
    assert payload["remediation"] == [
        "Subset replay requires MCP or Python. Call inspect_evidence, choose a "
        "bounded subset from logical_sources, and pass those sources to a named "
        "analysis tool or AnalysisRuntime.analyze."
    ]
