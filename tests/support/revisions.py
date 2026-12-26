"""Replace native bytes only during the provider read, before the final runtime check."""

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
