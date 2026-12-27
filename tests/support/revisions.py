"""Replace native bytes only during the provider read, before the final runtime check."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RuntimeFailure


def assert_rejects_revision(
    runtime: AnalysisRuntime,
    provider: Any,
    operation: str,
    source: PathSource,
    artifact: Path,
    revised: bytes,
) -> None:
    original = artifact.read_bytes()
    assert len(original) == len(revised) and original != revised
    analyze = provider.analyze

    def substitute(*args: Any, **kwargs: Any) -> Any:
        artifact.write_bytes(revised)
        try:
            return analyze(*args, **kwargs)
        finally:
            artifact.write_bytes(original)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(provider, "analyze", substitute)
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [source], {})
        assert failure.value.code == "MISSING_OR_CHANGED_INPUT"


def assert_worker_rejects_revision(
    runtime: AnalysisRuntime,
    operation: str,
    source: PathSource,
    revised: bytes,
    *,
    arguments: dict[str, Any] | None = None,
    message: str = "The worker input changed after admission.",
) -> None:
    """Expose the changed bytes only while the real worker session is open."""
    path = Path(source.path)
    original = path.read_bytes()
    assert original != revised
    dispatch = runtime.workers.run_typed_sync_session

    @contextmanager
    def revise_source(*args: Any, **kwargs: Any) -> Iterator[tuple[Any, Path]]:
        path.write_bytes(revised)
        try:
            with dispatch(*args, **kwargs) as session:
                yield session
        finally:
            # Final runtime revalidation must not mask a missed worker check.
            path.write_bytes(original)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime.workers, "run_typed_sync_session", revise_source)
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(operation, [source], arguments or {})
    assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
    assert failure.value.message == message
