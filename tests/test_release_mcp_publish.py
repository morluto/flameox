from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix" or shutil.which("bash") is None, reason="Bash workflow")
@settings(max_examples=20, deadline=None)
@given(
    propagation_failures=st.integers(0, 15),
    terminal=st.sampled_from(["success", "different_version", "denied"]),
    login_status=st.sampled_from([0, 17]),
)
@example(propagation_failures=1, terminal="success", login_status=0)
@example(propagation_failures=11, terminal="success", login_status=0)
@example(propagation_failures=12, terminal="success", login_status=0)
@example(propagation_failures=2, terminal="different_version", login_status=0)
@example(propagation_failures=0, terminal="denied", login_status=0)
@example(propagation_failures=1, terminal="success", login_status=17)
def test_registry_publish_retries_only_pending_requested_version(
    propagation_failures: int, terminal: str, login_status: int
) -> None:
    script = Path(__file__).parents[1] / "tools/publish_mcp_metadata.sh"
    version = "1.2.3"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        publisher = root / "mcp-publisher"
        publisher.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'printf "%s\\n" "$*" >> "$TEST_EVENTS"\n'
            'if [[ "$*" == "login github-oidc" ]]; then exit "$TEST_LOGIN_STATUS"; fi\n'
            '[[ "$*" == "publish server.json" ]]\n'
            'attempt=$(grep -c "^publish " "$TEST_EVENTS")\n'
            "if (( attempt <= TEST_PROPAGATION_FAILURES )); then\n"
            '  printf "version \'%s\' was not found (status: 404)\\n" "$TEST_VERSION" >&2\n'
            "  exit 7\n"
            "fi\n"
            'case "$TEST_TERMINAL" in\n'
            '  success) printf "Published\\n" ;;\n'
            "  different_version) printf \"version '9.9.9' was not found (status: 404)\\n\" >&2;"
            " exit 19 ;;\n"
            '  denied) printf "Forbidden (status: 403)\\n" >&2; exit 23 ;;\n'
            "esac\n"
        )
        publisher.chmod(0o755)
        (root / "server.json").write_text("{}")
        sleep = root / "sleep"
        sleep.write_text('#!/usr/bin/env bash\nprintf "sleep %s\\n" "$*" >> "$TEST_EVENTS"\n')
        sleep.chmod(0o755)
        events = root / "events"
        env = dict(
            os.environ,
            PATH=str(root) + os.pathsep + os.environ.get("PATH", os.defpath),
            TEST_EVENTS=str(events),
            TEST_LOGIN_STATUS=str(login_status),
            TEST_PROPAGATION_FAILURES=str(propagation_failures),
            TEST_TERMINAL=terminal,
            TEST_VERSION=version,
        )
        result = subprocess.run(
            ["bash", "-e", script, version],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        observed = events.read_text().splitlines()

    if login_status:
        assert result.returncode == login_status, result
        assert observed == ["login github-oidc"]
        return
    attempts = min(propagation_failures + 1, 12)
    assert observed == [
        "login github-oidc",
        *["publish server.json", "sleep 10"] * (attempts - 1),
        "publish server.json",
    ]
    expected_status = {"success": 0, "different_version": 19, "denied": 23}[terminal]
    assert result.returncode == (1 if propagation_failures >= 12 else expected_status), result
