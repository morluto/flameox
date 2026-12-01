"""Request-owned dependency preparation and session-local collector activation."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import anyio

from flameox.canonical import unique_json_object
from flameox.command_binding import ExecutableResolver
from flameox.executable_models import ResolvedExecutable
from flameox.execution import (
    INSTALLER_ENVIRONMENT_ALLOWLIST,
    ExecutionOutcome,
    ExecutionRequest,
    ProcessExecutionError,
    SubprocessBroker,
)
from flameox.providers.availability import MANAGED_PROVIDER_EXTRAS
from flameox.providers.environment import (
    DEFAULT_PREPARATION_TIMEOUT_SECONDS,
    MAX_PREPARATION_TIMEOUT_SECONDS,
    ProviderActivation,
    ProviderPreparation,
    ReleaseMatch,
    SetupFailure,
    active_provider_status,
    external_provider_requirements,
    mcp_launcher,
)
from flameox.request_work import run_joined_thread
from flameox.runtime_contracts import RequestLimits, RuntimeFailure
from flameox.runtime_errors import DomainError

# Keep the standalone collector aligned with the tested version in uv.lock.
PY_SPY_VERSION = "0.4.2"


class ProviderDependencies:
    """Own verified executable bindings, never an installed-provider inventory."""

    def __init__(
        self,
        broker: SubprocessBroker,
        scratch: Path,
        *,
        limits: RequestLimits,
        state_lock: anyio.Lock | None = None,
        preparation_scope: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        self.broker = broker
        self.scratch = scratch
        self._limits = limits
        self._preparation_scope = preparation_scope
        self._py_spy: ResolvedExecutable | None = None
        self._state_lock = state_lock or anyio.Lock()

    def py_spy_executable(self) -> str | None:
        if self._py_spy is None:
            return None
        try:
            current = self._bind(str(self._py_spy.invocation_path))
        except (DomainError, OSError) as error:
            raise self._expired_collector() from error
        if current.identity != self._py_spy.identity:
            raise self._expired_collector()
        return str(current.invocation_path)

    @staticmethod
    def _expired_collector() -> RuntimeFailure:
        return RuntimeFailure(
            "UNAVAILABLE_CAPABILITY",
            "The prepared collector is missing or changed; prepare py-spy again before capture.",
            retryable=True,
            details={"provider_id": "py-spy"},
            remediation=("Prepare py-spy again, reconnect if directed, then retry capture.",),
        )

    def verify_capture_binding(self, provider_id: str, binding: ResolvedExecutable) -> None:
        if (
            provider_id == "py-spy"
            and self._py_spy is not None
            and (
                binding.identity != self._py_spy.identity
                or binding.invocation_path != self._py_spy.invocation_path
            )
        ):
            raise self._expired_collector()

    def _bind(self, executable: str) -> ResolvedExecutable:
        return ExecutableResolver().require_host_tool(
            executable, cwd=self.scratch, environment=dict(os.environ)
        )

    async def _run(self, argv: list[str], timeout: int) -> ExecutionOutcome:
        try:
            request = ExecutionRequest(
                argv=tuple(argv),
                executable_binding=self._bind(argv[0]),
                cwd=self.scratch,
                allowed_working_roots=(self.scratch,),
                environment_allowlist=INSTALLER_ENVIRONMENT_ALLOWLIST,
                timeout_seconds=timeout,
                max_output_bytes=256 * 1024,
            )
            result = await self.broker.run(request)
        except (DomainError, ProcessExecutionError, OSError) as error:
            raise SetupFailure(
                "Provider preparation could not complete; verify uvx availability, package "
                "index access, platform support, and the preparation timeout."
            ) from error
        if getattr(result.process.termination, "exit_code", None) != 0:
            raise SetupFailure(
                "Provider preparation failed; verify package availability and platform support."
            )
        return result

    async def _prepare_py_spy(self, timeout: int) -> tuple[ResolvedExecutable, list[str]]:
        try:
            if self.py_spy_executable() is not None:
                assert self._py_spy is not None
                return self._py_spy, []
        except RuntimeFailure:
            pass  # This explicit preparation request authorizes resolving a new binding.
        adjacent = Path(sys.executable).with_name("py-spy.exe" if os.name == "nt" else "py-spy")
        if adjacent.is_file():
            output = await self._run([str(adjacent), "--version"], min(timeout, 10))
            if output.stdout.strip() == f"py-spy {PY_SPY_VERSION}".encode():
                return output.executable_binding, []
        probe = (
            "import importlib.metadata,json,os,sysconfig; "
            "from pathlib import Path; "
            "print(json.dumps({'version':importlib.metadata.version('py-spy'),"
            "'executable':str(Path(sysconfig.get_path('scripts')) / "
            "('py-spy.exe' if os.name == 'nt' else 'py-spy'))}))"
        )
        command = [
            "uvx",
            "--isolated",
            "--python",
            "3.12",
            "--from",
            f"py-spy=={PY_SPY_VERSION}",
            "python",
            "-c",
            probe,
        ]
        output = await self._run(command, timeout)
        try:
            receipt = json.loads(output.stdout, object_pairs_hook=unique_json_object)
            if receipt["version"] != PY_SPY_VERSION:
                raise ValueError("version mismatch")
            path = Path(receipt["executable"])
            if not path.is_absolute():
                raise ValueError("non-absolute collector")
            version = await self._run([str(path), "--version"], min(timeout, 10))
            if version.stdout.strip() != f"py-spy {PY_SPY_VERSION}".encode():
                raise ValueError("collector version mismatch")
        except (KeyError, TypeError, ValueError, DomainError, OSError, RecursionError) as error:
            raise SetupFailure("Prepared collector identity could not be verified.") from error
        return version.executable_binding, command

    async def prepare(
        self,
        providers: list[str],
        timeout_seconds: int = DEFAULT_PREPARATION_TIMEOUT_SECONDS,
    ) -> ProviderPreparation:
        with self._preparation_scope():
            if not 1 <= timeout_seconds <= MAX_PREPARATION_TIMEOUT_SECONDS:
                raise SetupFailure("Invalid provider preparation timeout.")
            try:
                with anyio.fail_after(timeout_seconds):
                    return await self._prepare(providers, timeout_seconds)
            except TimeoutError as error:
                raise SetupFailure("Provider preparation exceeded its overall timeout.") from error

    async def _prepare(self, providers: list[str], timeout_seconds: int) -> ProviderPreparation:
        requested = list(dict.fromkeys(providers))
        launcher_command, launcher_args = mcp_launcher(requested)
        managed = [item for item in requested if item in MANAGED_PROVIDER_EXTRAS]
        command: list[str] = []
        collector: ResolvedExecutable | None = None
        if "py-spy" in managed:
            collector, command = await self._prepare_py_spy(timeout_seconds)
        server_providers = [item for item in managed if item != "py-spy"]
        activation = (
            active_provider_status(server_providers)
            if server_providers
            else ProviderActivation.READY
        )
        if server_providers and activation != ProviderActivation.READY:
            # The launcher still names the complete desired server environment. Preparing
            # it neither changes active imports nor discards unrelated collector bindings.
            command = [launcher_command, *launcher_args, "--version"]
            output = await self._run(command, timeout_seconds)
            if (
                ReleaseMatch.for_running_release(output.stdout.decode(errors="replace"))
                is not ReleaseMatch.SAME
            ):
                raise SetupFailure("Prepared Flameox release does not match the running release.")
        server_args = [*launcher_args, "mcp", "serve"]
        if ceilings := self._limits.model_dump(exclude_defaults=True):
            server_args.extend(["--limits", json.dumps(ceilings, separators=(",", ":"))])
        preparation = ProviderPreparation(
            requested,
            managed,
            external_provider_requirements(requested),
            command,
            launcher_command,
            server_args,
            activation if managed else ProviderActivation.NOT_APPLICABLE,
        )
        # Publish session state only after every requested preparation succeeds.
        # Admission may be hashing the previous binding in a worker thread. Join
        # the runtime's state boundary before replacing that binding; preparation
        # subprocesses themselves do not hold this lock.
        if collector is not None:
            async with self._state_lock:
                try:
                    current = await run_joined_thread(
                        lambda: self._bind(str(collector.invocation_path))
                    )
                except (DomainError, OSError) as error:
                    raise SetupFailure(
                        "Verified collector disappeared during preparation."
                    ) from error
                if current.identity != collector.identity:
                    raise SetupFailure("Verified collector changed during preparation.")
                await anyio.lowlevel.checkpoint_if_cancelled()
                self._py_spy = collector
        return preparation
