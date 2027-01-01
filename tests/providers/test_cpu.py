from __future__ import annotations

import cProfile
import errno
import json
import marshal
import os
import profile as python_profile
import pstats
import signal
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import anyio
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from flameox.filesystem import BoundedFileSystem
from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import (
    CaptureTarget,
    PathSource,
    RuntimeFailure,
)


@settings(max_examples=5, deadline=None)
@given(samples=st.integers(1, 32), fault=st.sampled_from((errno.EIO, errno.EACCES, errno.ENOENT)))
@example(samples=1, fault=errno.EIO)
def test_speedscope_decoder_preserves_read_failure_after_admission(
    samples: int, fault: int
) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        profile = root / "native.json"
        profile.write_text(
            json.dumps(
                {
                    "shared": {"frames": [{"name": "work"}]},
                    "profiles": [
                        {
                            "type": "sampled",
                            "unit": "seconds",
                            "samples": [[0]] * samples,
                            "weights": [1] * samples,
                        }
                    ],
                }
            )
        )
        source = PathSource(path=str(profile), format="py-spy")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        native_open = BoundedFileSystem._open_beneath
        opened = 0

        def interrupt_decode(parent: Path, relative: Path) -> int:
            nonlocal opened
            if parent / relative == profile:
                opened += 1
                if opened == 2:
                    raise OSError(fault, "decoder descriptor unavailable")
            return native_open(parent, relative)

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(BoundedFileSystem, "_open_beneath", staticmethod(interrupt_decode))
                with pytest.raises(RuntimeFailure) as error:
                    runtime.analyze("rank_cpu_hotspots", [source], {})
            assert error.value.code == (
                "MISSING_OR_CHANGED_INPUT" if fault == errno.ENOENT else "IO_FAILURE"
            )
            assert not list((root / "store").glob("*"))
            result = runtime.analyze("rank_cpu_hotspots", [source], {})
            assert result["blocks"][1]["rows"][0]["function"] == "work"
            assert result["blocks"][0]["values"]["sample_count"] == samples
        finally:
            runtime.close()


def test_pstats_profile_is_bounded_deterministic_cpu_evidence(tmp_path: Path) -> None:
    profile = tmp_path / "profile.pstats"

    def work() -> int:
        return sum(range(20))

    profiler = cProfile.Profile()
    profiler.runcall(work)
    profiler.dump_stats(profile)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="pstats", producer="cProfile")],
            {"metric": "cumulative_time_seconds"},
        )
    finally:
        runtime.close()

    assert result["provider"]["id"] == "python-pstats"
    assert result["blocks"][0]["values"]["metric"] == "cumulative_time_seconds"
    work_row = next(row for row in result["blocks"][1]["rows"] if row["function"] == "work")
    assert work_row["total_calls"] == 1
    assert work_row["primitive_calls"] == 1
    assert work_row["cumulative_time_seconds"] >= work_row["self_time_seconds"]
    assert any("no compatibility guarantee" in item for item in result["limitations"])


@pytest.mark.process
@pytest.mark.parametrize("profiler_kind", ["cProfile", "profile"])
def test_pstats_caller_projection_filters_direction_without_losing_edge_metrics(
    tmp_path: Path,
    profiler_kind: str,
) -> None:
    profile = tmp_path / "callers.pstats"

    def leaf() -> int:
        return sum(range(20))

    def caller() -> int:
        return leaf()

    profiler = cProfile.Profile() if profiler_kind == "cProfile" else python_profile.Profile()
    profiler.runcall(caller)
    profiler.dump_stats(profile)
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_cpu_callers",
            [PathSource(path=str(profile), format="pstats", producer=profiler_kind)],
            {"function": "leaf", "direction": "callers"},
        )
    finally:
        runtime.close()

    assert result["provider"]["id"] == "python-pstats"
    assert result["blocks"][0]["values"]["edge_count"] == 1
    assert result["coverage"]["rows_observed"] == 1
    row = result["blocks"][1]["rows"][0]
    assert row["caller_function"] == "caller"
    assert row["callee_function"] == "leaf"
    assert row["total_calls"] == 1
    if profiler_kind == "cProfile":
        assert row["cumulative_time_seconds"] >= row["self_time_seconds"]
    else:
        assert row["self_time_seconds"] is None
        assert row["cumulative_time_seconds"] is None


@pytest.mark.process
@pytest.mark.parametrize("operation", ["rank_cpu_hotspots", "inspect_cpu_callers"])
@pytest.mark.parametrize(
    "invalid",
    [
        "self_nan",
        "cumulative_inf",
        "negative_count",
        "fractional_count",
        "edge_nan",
        "unresolved_caller",
    ],
)
def test_pstats_rejects_invalid_measurements_before_projection(
    tmp_path: Path, operation: str, invalid: str
) -> None:
    artifact = tmp_path / "invalid.pstats"
    values: list[Any] = [1, 1, 0.1, 0.2, {}]
    if invalid == "self_nan":
        values[2] = float("nan")
    elif invalid == "cumulative_inf":
        values[3] = float("inf")
    elif invalid == "negative_count":
        values[0] = -1
    elif invalid == "fractional_count":
        values[1] = 1.5
    elif invalid == "edge_nan":
        values[4] = {("app.py", 1, "work"): (1, 1, float("nan"), 0.2)}
    else:
        values[4] = {("caller.py", 1, "caller"): (1, 1, 0.1, 0.2)}
    artifact.write_bytes(marshal.dumps({("app.py", 1, "work"): tuple(values)}))
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        with pytest.raises(RuntimeFailure) as failure:
            runtime.analyze(
                operation,
                [PathSource(path=str(artifact), format="pstats")],
                {"function": "absent"} if operation == "inspect_cpu_callers" else {},
            )
        assert failure.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()


@pytest.mark.process
@settings(max_examples=5, deadline=None)
@given(
    bad_key=st.sampled_from(
        [
            ("app.py", 1.5, "work"),
            ("app.py", True, "work"),
            ("app.py", "1", "work"),
            (7, 1, "work"),
            ("app.py", 1, 7),
            "abc",
        ]
    )
)
@example(bad_key=("app.py", True, "work"))
def test_pstats_rejects_malformed_function_and_caller_identities(bad_key: object) -> None:
    from tempfile import TemporaryDirectory

    good = ("app.py", 1, "work")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.pstats"
        source = PathSource(path=str(path), format="pstats")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            profiles: list[dict[object, Any]] = [
                {bad_key: (1, 1, 0.1, 0.2, {})},
                {good: (1, 1, 0.1, 0.2, {bad_key: 1})},
            ]
            for stats in profiles:
                path.write_bytes(marshal.dumps(stats))
                for operation in ("rank_cpu_hotspots", "inspect_cpu_callers"):
                    with pytest.raises(RuntimeFailure) as failure:
                        runtime.analyze(operation, [source], {})
                    assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.process
@given(total=st.integers(0, 2**54), excess=st.integers(1, 255))
@settings(max_examples=8, deadline=None)
def test_pstats_rejects_primitive_calls_exceeding_total(total: int, excess: int) -> None:
    from tempfile import TemporaryDirectory

    key = ("app.py", 1, "work")
    primitive = total + excess
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.pstats"
        source = PathSource(path=str(path), format="pstats")
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for operation, row in (
                ("rank_cpu_hotspots", (primitive, total, 0, 0, {})),
                ("inspect_cpu_callers", (total, total, 0, 0, {key: (total, primitive, 0, 0)})),
            ):
                path.write_bytes(marshal.dumps({key: row}))
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, [source], {})
                assert failure.value.code == "DECODE_FAILURE"
        finally:
            runtime.close()


@pytest.mark.process
@settings(max_examples=12, deadline=None)
@given(
    base=st.integers(2**53, 2**60),
    metric=st.sampled_from(("primitive_calls", "total_calls")),
)
@example(base=2**53, metric="total_calls")
def test_pstats_ranks_exact_counts(base: int, metric: str) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.pstats"
        path.write_bytes(
            marshal.dumps(
                {
                    ("a.py", 1, "lower"): (base, base, 0, 0, {}),
                    ("z.py", 1, "higher"): (base + 1, base + 1, 0, 0, {}),
                }
            )
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            source = PathSource(path=str(path), format="pstats")
            ranks = runtime.analyze("rank_cpu_hotspots", [source], {"metric": metric})
            assert [row["function"] for row in ranks["blocks"][1]["rows"]] == ["higher", "lower"]

        finally:
            runtime.close()


@pytest.mark.process
@settings(deadline=None)
@given(depth=st.integers(2, 9))
def test_pstats_distinguishes_recursive_edge_counts(depth: int) -> None:
    from tempfile import TemporaryDirectory

    def a_counted_recur(n: int) -> None:
        if n:
            a_counted_recur(n - 1)

    def z_timed_recur(n: int) -> None:
        if n:
            z_timed_recur(n - 1)

    with TemporaryDirectory() as directory:
        root = Path(directory)
        counted, timed, merged = (root / name for name in ("counted", "timed", "merged"))
        native = python_profile.Profile()
        native.runcall(a_counted_recur, depth)
        native.dump_stats(counted)
        instrumented = cProfile.Profile(timer=lambda: 0.0)
        instrumented.runcall(z_timed_recur, depth)
        instrumented.dump_stats(timed)
        pstats.Stats(str(counted)).add(str(timed)).dump_stats(merged)
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            edges = runtime.analyze(
                "inspect_cpu_callers",
                [PathSource(path=str(merged), format="pstats")],
                {"function": "_recur"},
            )
        finally:
            runtime.close()
    recursive = [
        (
            row["callee_function"],
            row["total_calls"],
            row["primitive_calls"],
            row["cumulative_time_seconds"],
        )
        for row in edges["blocks"][1]["rows"]
        if row["caller_function"] == row["callee_function"]
    ]
    assert recursive == [("z_timed_recur", depth, 1, 0.0), ("a_counted_recur", depth, None, None)]
    assert any("count-only" in message.lower() for message in edges["limitations"])


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            {},
            [(0, "work", "work", 3.0, 2), (0, "main", "work", 2.0, 1), (1, "main", "work", 0.5, 1)],
        ),
        (
            {"function": "main", "direction": "callees"},
            [(0, "main", "work", 2.0, 1), (1, "main", "work", 0.5, 1)],
        ),
        ({"function": "main", "direction": "callers"}, []),
        ({"function": "absent"}, []),
    ],
)
def test_sampled_callers_preserve_weights_recursion_and_profile_identity(
    tmp_path: Path, arguments: dict[str, str], expected: list[tuple[int, str, str, float, int]]
) -> None:
    profile = tmp_path / "callers.json"
    profile.write_text(
        json.dumps(
            {
                "shared": {"frames": [{"name": "main"}, {"name": "work"}]},
                "profiles": [
                    {
                        "type": "sampled",
                        "unit": "seconds",
                        "samples": [[0, 1, 1, 1], [1, 1]],
                        "weights": [2, 1],
                    },
                    {
                        "type": "sampled",
                        "unit": "milliseconds",
                        "samples": [[0, 1]],
                        "weights": [500],
                    },
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "inspect_cpu_callers", [PathSource(path=str(profile), format="py-spy")], arguments
        )
    finally:
        runtime.close()
    rows = result["blocks"][1]["rows"]
    assert [
        (
            row["profile_index"],
            row["caller_function"],
            row["callee_function"],
            row["weight"],
            row["sample_count"],
        )
        for row in rows
    ] == expected
    assert all(row["unit"] == "seconds" for row in rows)
    assert result["blocks"][0]["values"]["edge_count"] == len(expected)
    assert any("not function invocation counts" in item for item in result["limitations"])


@pytest.mark.parametrize("units", [("seconds", "none"), ("bytes",)])
def test_speedscope_rejects_incompatible_or_unsupported_units(
    tmp_path: Path, units: tuple[str, ...]
) -> None:
    profile = tmp_path / "mixed-units.speedscope.json"
    profile.write_text(
        json.dumps(
            {
                "shared": {"frames": [{"name": "work"}]},
                "profiles": [
                    {"type": "sampled", "unit": unit, "samples": [[0]], "weights": [1]}
                    for unit in units
                ],
            }
        )
    )
    with pytest.raises(RuntimeFailure) as failure:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            runtime.analyze(
                "rank_cpu_hotspots",
                [PathSource(path=str(profile), format="py-spy", producer="py-spy")],
                {},
            )
        finally:
            runtime.close()

    assert failure.value.code == "UNSUPPORTED_FORMAT"


@pytest.mark.parametrize("operation", ["rank_cpu_hotspots", "inspect_cpu_callers"])
@given(
    unit=st.sampled_from(["none", "seconds", "milliseconds", "microseconds", "nanoseconds"]),
    count=st.integers(1, 7),
    supply_weights=st.booleans(),
    explicit_null=st.booleans(),
)
@example(unit="seconds", count=2, supply_weights=False, explicit_null=False)
@example(unit="nanoseconds", count=2, supply_weights=False, explicit_null=True)
@settings(max_examples=12, deadline=None)
def test_speedscope_only_defaults_weights_for_sample_counts(
    operation: str, unit: str, count: int, supply_weights: bool, explicit_null: bool
) -> None:
    from tempfile import TemporaryDirectory

    profile: dict[str, object] = {"type": "sampled", "unit": unit, "samples": [[0, 1]] * count}
    if supply_weights:
        profile["weights"] = [2] * count
    elif explicit_null:
        profile["weights"] = None
    with TemporaryDirectory() as directory:
        root = Path(directory)
        artifact = root / "speedscope.json"
        artifact.write_text(
            json.dumps(
                {
                    "shared": {
                        "frames": [{"name": "caller", "line": True}, {"name": "callee", "line": 24}]
                    },
                    "profiles": [profile],
                }
            )
        )
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            sources = [PathSource(path=str(artifact), format="py-spy")]
            if not supply_weights and unit != "none":
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
                assert failure.value.code == "DECODE_FAILURE"
                return
            result = runtime.analyze(operation, sources, {})
        finally:
            runtime.close()
    scale = {"milliseconds": 1e-3, "microseconds": 1e-6, "nanoseconds": 1e-9}.get(unit, 1)
    rows = result["blocks"][1]["rows"]
    candidate = (
        rows[0]
        if operation == "inspect_cpu_callers"
        else next(row for row in rows if row["function"] == "callee")
    )
    field = "weight" if operation == "inspect_cpu_callers" else "self_weight"
    assert candidate[field] == pytest.approx(count * (2 if supply_weights else 1) * scale)
    if operation == "inspect_cpu_callers":
        assert candidate["caller_line"] is None
        assert candidate["callee_line"] == 24
    else:
        assert candidate["line"] == 24
        assert any(row["function"] == "caller" and row["line"] is None for row in rows)


@settings(max_examples=8, deadline=None)
@given(weight=st.integers(10**309, 10**500))
@example(weight=10**400)
def test_speedscope_rejects_a_weight_that_cannot_be_represented(weight: int) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        profile = tmp_path / "overflow.speedscope.json"
        profile.write_text(
            json.dumps(
                {
                    "shared": {"frames": [{"name": "work"}]},
                    "profiles": [
                        {
                            "type": "sampled",
                            "unit": "seconds",
                            "samples": [[0]],
                            "weights": [weight],
                        }
                    ],
                }
            )
        )
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "rank_cpu_hotspots",
                    [PathSource(path=str(profile), format="py-spy", producer="py-spy")],
                    {},
                )
        finally:
            runtime.close()

    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize("weight", [1, -999, "invalid", float("nan")])
def test_pyspy_speedscope_profile_keeps_resolved_samples_when_one_stack_is_empty(
    tmp_path: Path,
    weight: int | str | float,
) -> None:
    profile = tmp_path / "profile.speedscope.json"
    profile.write_text(
        json.dumps(
            {
                "shared": {"frames": [{"name": "work", "file": "app.py", "line": 4}]},
                "profiles": [
                    {
                        "type": "sampled",
                        "samples": [[], [0]],
                        "weights": [weight, 2],
                    }
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        if weight != 1:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "rank_cpu_hotspots", [PathSource(path=str(profile), format="py-spy")], {}
                )
            assert failure.value.code == "DECODE_FAILURE"
            return
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="py-spy", producer="py-spy")],
            {},
        )
    finally:
        runtime.close()

    assert result["blocks"][0]["values"] == {
        "frame_count": 1,
        "sample_count": 2,
        "weight_unit": "samples",
        "unresolved_sample_count": 1,
    }
    assert result["blocks"][1]["rows"] == [
        {
            "frame_index": 0,
            "function": "work",
            "file": "app.py",
            "line": 4,
            "column": None,
            "self_weight": 2.0,
            "inclusive_weight": 2.0,
            "unit": "samples",
        }
    ]
    assert any("1 of 2" in limitation for limitation in result["limitations"])


def test_collapsed_perf_stacks_are_bounded_cpu_evidence(tmp_path: Path) -> None:
    profile = tmp_path / "perf.collapsed"
    profile.write_text("main;scan 7\nmain;parse 2\nmain;scan 3\n")
    runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
    try:
        result = runtime.analyze(
            "rank_cpu_hotspots",
            [PathSource(path=str(profile), format="perf", producer="perf")],
            {},
        )
        profile.write_bytes(b"x" * (256 * 1024 + 1))
        with pytest.raises(RuntimeFailure) as oversized:
            runtime.analyze(
                "rank_cpu_hotspots",
                [PathSource(path=str(profile), format="perf", producer="perf")],
                {},
            )
        assert oversized.value.code == "LIMIT_EXCEEDED"
        for native in (
            f"main;scan {'9' * 5_000}\n",
            "main;scan \u00b2\n",
            f"main;scan {'9' * 4_300}\n" * 2,
        ):
            profile.write_text(native)
            with pytest.raises(RuntimeFailure) as malformed:
                runtime.analyze(
                    "rank_cpu_hotspots",
                    [PathSource(path=str(profile), format="perf", producer="perf")],
                    {},
                )
            assert malformed.value.code == "DECODE_FAILURE"
    finally:
        runtime.close()

    assert result["provider"]["id"] == "perf-collapsed"
    assert result["blocks"][0]["values"]["sample_count"] == 12
    assert result["blocks"][1]["rows"] == [
        {"function": "scan", "self_samples": 10, "unit": "samples"},
        {"function": "parse", "self_samples": 2, "unit": "samples"},
    ]


def test_pyspy_capture_rejects_ambient_path_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workload_python = sys.executable
    unmanaged_bin = tmp_path / "control" / "bin"
    unmanaged_bin.mkdir(parents=True)
    unmanaged_python = unmanaged_bin / "python"
    unmanaged_python.symlink_to(workload_python)
    monkeypatch.setattr("flameox.runtime.sys.executable", str(unmanaged_python))
    executable = tmp_path / "bin" / "py-spy"
    executable.parent.mkdir()
    profile = {
        "shared": {"frames": [{"name": "captured"}]},
        "profiles": [{"type": "sampled", "samples": [[0]], "weights": [1]}],
    }
    executable.write_text(
        f"#!{workload_python}\n"
        "import json, pathlib, sys\n"
        "arguments = sys.argv[1:]\n"
        "output = pathlib.Path(arguments[arguments.index('--output') + 1])\n"
        f"output.write_text(json.dumps({profile!r}))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(executable.parent) + os.pathsep + os.environ["PATH"])

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[workload_python, "-c", "print('target')"],
                        cwd=str(tmp_path),
                        provider_id="py-spy",
                        capture_arguments={"rate": 250, "gil": True},
                    ),
                    "rank_cpu_hotspots",
                )
        finally:
            runtime.close()

        assert failure.value.code == "UNAVAILABLE_CAPABILITY"

    anyio.run(exercise)


@pytest.mark.process
def test_wrapped_capture_revalidates_workload_after_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    collector = tmp_path / "bin" / "perf"
    collector.parent.mkdir()
    collector.write_text(f"#!{sys.executable}\nraise SystemExit(99)\n")
    collector.chmod(0o755)
    workload = tmp_path / "workload"
    workload.write_text(f"#!{sys.executable}\nprint('original')\n")
    workload.chmod(0o755)
    monkeypatch.setenv("PATH", str(collector.parent) + os.pathsep + os.environ["PATH"])

    async def exercise() -> None:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")

        async def replace_workload(current: int, _total: int, _message: str) -> None:
            if current == 0:
                workload.write_text(f"#!{sys.executable}\nprint('replacement')\n")

        try:
            with pytest.raises(RuntimeFailure) as failure:
                await runtime.capture_and_analyze(
                    CaptureTarget(
                        argv=[str(workload)],
                        cwd=str(tmp_path),
                        provider_id="perf",
                        capture_arguments={"frequency": 99, "call_graph": "fp"},
                    ),
                    "rank_cpu_hotspots",
                    progress=replace_workload,
                )
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
        finally:
            runtime.close()

    anyio.run(exercise)


@pytest.mark.process
@settings(max_examples=8, deadline=None)
@example(["hot", "hot", "[unknown]", "fn (inlined)", "fn+0x1"])
@given(
    st.lists(
        st.sampled_from(
            ["a;b", "a:b", "ns::fn(void (*)(int, int))", "fn+0x1", "fn (inlined)", "[unknown]"]
        ),
        min_size=1,
        max_size=12,
    )
)
def test_perf_data_counts_native_leaf_symbols_without_aliasing(symbols: list[str]) -> None:
    from collections import Counter
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        native = root / "perf.data"
        dsos = ["/app", "/lib (deleted)", "/build (v2)/mod(ule"]
        frames = []
        for index, symbol in enumerate(symbols):
            text = symbol if symbol == "[unknown]" else f"{symbol}+0x{index:x}"
            frames.append((text, dsos[index % len(dsos)], index % 4 == 3 and symbol != "[unknown]"))
        native.write_text(json.dumps(frames))
        decoder = root / "perf"
        decoder.write_text(
            f"#!{sys.executable}\nfrom pathlib import Path\nimport json, sys\n"
            "fields = (sys.argv[sys.argv.index('--fields') + 1].split(',')\n"
            "          if '--fields' in sys.argv else ['ip', 'sym', 'symoff', 'dso'])\n"
            "samples = json.loads(Path(sys.argv[-1]).read_text())\n"
            "caller = 'caller+0x0' + (' (/app)' if 'dso' in fields else '')\n"
            "for i, (symbol, dso, inlined) in enumerate(samples):\n"
            "    suffix = ' (inlined)' if inlined else f' ({dso})' if 'dso' in fields else ''\n"
            "    header = 'app cycles:' if '--fields' not in sys.argv else ''\n"
            "    if i % 4 in (1, 2):\n"
            "        print(f'{header} {0x7f01:16x} {symbol}{suffix}')\n"
            "    else:\n"
            "        print(header)\n"
            "        print(f'\\t{0x7f01:16x} {symbol}{suffix}')\n"
            "        print(f'\\t{0x7f02:16x} {caller}')\n"
            "        print()\n"
        )
        decoder.chmod(0o755)
        patch.setenv("PATH", str(root) + os.pathsep + os.environ["PATH"])
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            result = runtime.analyze(
                "rank_cpu_hotspots", [PathSource(path=str(native), format="perf-data")], {}
            )
        finally:
            runtime.close()
    assert result["blocks"][0]["values"]["sample_count"] == len(symbols)
    assert {row["function"]: row["self_samples"] for row in result["blocks"][1]["rows"]} == Counter(
        symbols
    )


@pytest.mark.process
@settings(max_examples=4, deadline=None)
@given(code=st.integers(1, 255), count=st.integers(1, 32))
@example(code=7, count=1)
@example(code=None, count=1)
def test_perf_decoder_failure_retains_diagnostics_and_discards_samples(
    code: int | None, count: int
) -> None:
    if code is None:
        terminate = "os.kill(os.getpid(), signal.SIGTERM)"
        expected_termination: dict[str, object] = {"kind": "signalled", "signal": signal.SIGTERM}
    else:
        terminate = f"raise SystemExit({code})"
        expected_termination = {"kind": "exited", "exit_code": code}
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        decoder = tmp_path / "perf"
        decoder.write_text(
            f"#!{sys.executable}\n"
            "import os, signal, sys\n"
            f"for _ in range({count}):\n"
            "    print('app 1 [000] 1.000: cycles:')\n"
            "    print('        7f01 leaf+0x10 (/opt/app)', flush=True)\n"
            "print('decoder failed', file=sys.stderr, flush=True)\n"
            f"{terminate}\n"
        )
        decoder.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
        native = tmp_path / "perf.data"
        native.write_bytes(b"native")
        runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
        try:
            with pytest.raises(RuntimeFailure) as failure:
                runtime.analyze(
                    "rank_cpu_hotspots", [PathSource(path=str(native), format="perf-data")], {}
                )
            assert failure.value.code == "DECODE_FAILURE"
            details = failure.value.details
            assert details["decoder_exit_code"] == expected_termination.get("exit_code")
            assert details["decoder_termination"] == expected_termination
            assert details["stdout_bytes"] > 0
            assert details["decoder_stderr"] == "decoder failed\n"
            assert details["decoder_stderr_retained_bytes"] == 15
            assert details["decoder_stderr_omitted_bytes"] == 0
            assert not list((runtime.scratch / "conversions").iterdir())
        finally:
            runtime.close()


@pytest.mark.process
@pytest.mark.parametrize("subprocesses", [True, False])
def test_py_spy_capture_executes_managed_tool_when_request_path_is_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subprocesses: bool,
) -> None:
    workload_python = sys.executable
    managed_bin = tmp_path / "managed" / "bin"
    managed_bin.mkdir(parents=True)
    managed_python = managed_bin / "python"
    managed_python.symlink_to(workload_python)
    managed_pyspy = managed_bin / "py-spy"
    managed_pyspy.write_text(
        f"#!{workload_python}\n"
        "import json, sys\n"
        "output = sys.argv[sys.argv.index('--output') + 1]\n"
        "document = {\n"
        "    'shared': {'frames': [{'name': 'work', 'file': 'work.py', 'line': 1}]},\n"
        "    'profiles': [{'type': 'sampled', 'samples': [[0]], 'weights': [1.0]}],\n"
        "}\n"
        "with open(output, 'w') as stream:\n"
        "    json.dump(document, stream)\n"
    )
    managed_pyspy.chmod(0o755)
    monkeypatch.setattr("flameox.runtime.sys.executable", str(managed_python))

    async def exercise() -> tuple[dict[str, Any], dict[str, Any]]:
        runtime = AnalysisRuntime(evidence_directory=tmp_path / ".flameox")
        try:
            result = await runtime.capture_and_analyze(
                CaptureTarget(
                    argv=[workload_python, "-c", "sum(range(100))"],
                    environment={"PATH": ""},
                    cwd=str(tmp_path),
                    provider_id="py-spy",
                    capture_arguments={"subprocesses": subprocesses},
                ),
                "rank_cpu_hotspots",
                preserve=True,
            )
            manifest = runtime.read_evidence(result["preserved"]["evidence_id"])
            return result, manifest
        finally:
            runtime.close()

    result, manifest = anyio.run(exercise)
    execution = result["capture"]["executions"][0]
    assert execution["capture_argv"][0] == str(managed_pyspy)
    assert ("--subprocesses" in execution["capture_argv"]) is subprocesses
    assert execution["status"] == "succeeded"
    assert result["provider"]["id"] == "py-spy-speedscope"
    expected_scope = "newly created Python subprocesses" if subprocesses else "target process only"
    assert any(expected_scope in item for item in result["limitations"])
    assert manifest["body"]["capture_request"]["target"]["capture_arguments"] == {
        "subprocesses": subprocesses
    }


@pytest.mark.parametrize("operation", ["rank_cpu_hotspots", "inspect_cpu_callers"])
@pytest.mark.parametrize("weight", [2**53 + 1, 1e308])
def test_speedscope_preserves_exact_counts_and_rejects_overflowed_totals(
    tmp_path: Path, operation: str, weight: int | float
) -> None:
    profile = tmp_path / "weighted.json"
    profile.write_text(
        json.dumps(
            {
                "shared": {"frames": [{"name": "root"}, {"name": "leaf"}]},
                "profiles": [
                    {
                        "type": "sampled",
                        "unit": "none",
                        "samples": [[0, 1], [0, 1]],
                        "weights": [weight, weight],
                    }
                ],
            }
        )
    )
    runtime = AnalysisRuntime(evidence_directory=tmp_path / "store")
    try:
        if isinstance(weight, float):
            with pytest.raises(RuntimeFailure) as caught:
                runtime.analyze(operation, [PathSource(path=str(profile), format="py-spy")], {})
            assert caught.value.code == "LIMIT_EXCEEDED"
        else:
            result = runtime.analyze(
                operation, [PathSource(path=str(profile), format="py-spy")], {}
            )
            row = result["blocks"][1]["rows"][0]
            assert row["self_weight" if operation == "rank_cpu_hotspots" else "weight"] == str(
                weight * 2
            )
    finally:
        runtime.close()


@pytest.mark.parametrize(
    ("operation", "format_name", "weight_field"),
    [
        ("rank_cpu_hotspots", "py-spy", "self_weight"),
        ("inspect_cpu_callers", "py-spy", "weight"),
        ("rank_cpu_hotspots", "perf", "self_samples"),
    ],
)
@pytest.mark.parametrize("change", ["remove", "restore"])
@given(weight=st.integers(2, 2**32))
@settings(max_examples=8, deadline=None)
def test_cpu_analysis_rejects_input_changes_and_retries_from_the_admitted_bytes(
    operation: str, format_name: str, weight_field: str, change: str, weight: int
) -> None:
    from tempfile import TemporaryDirectory

    def profile(sample_weight: int) -> str:
        if format_name == "perf":
            return f"root;leaf {sample_weight}\n"
        return json.dumps(
            {
                "shared": {"frames": [{"name": "root"}, {"name": "leaf"}]},
                "profiles": [
                    {
                        "type": "sampled",
                        "unit": "none",
                        "samples": [[0, 1]],
                        "weights": [sample_weight],
                    }
                ],
            }
        )

    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "profile.json"
        sources = [PathSource(path=str(artifact), format=format_name)]
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        decode = runtime.cpu_profiles.analyze

        def change_then_decode(*args: Any, **kwargs: Any) -> Any:
            if change == "remove":
                artifact.unlink()
                return decode(*args, **kwargs)
            revised = profile(weight ^ 1)
            assert len(revised) == len(admitted) and revised != admitted
            artifact.write_text(revised)
            try:
                return decode(*args, **kwargs)
            finally:
                artifact.write_text(admitted)

        try:
            artifact.write_text(profile(weight + 2))
            assert runtime.analyze(operation, sources, {})["coverage"]["complete"]
            admitted = profile(weight)
            artifact.write_text(admitted)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.cpu_profiles, "analyze", change_then_decode)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze(operation, sources, {})
            assert failure.value.code == "MISSING_OR_CHANGED_INPUT"

            artifact.write_text(admitted)
            retry = runtime.analyze(operation, sources, {})
            assert retry["blocks"][1]["rows"][0][weight_field] == weight
        finally:
            runtime.close()


@given(weight=st.integers(2, 2**32))
@settings(max_examples=8, deadline=None)
def test_collapsed_perf_verifies_bytes_before_returning_a_malformed_decode_error(
    weight: int,
) -> None:
    from tempfile import TemporaryDirectory

    def profile(sample_weight: int) -> str:
        return f"root;leaf {sample_weight}\n"

    admitted = profile(weight)
    count = str(weight)
    malformed = f"root;leaf {'x' * len(count)}\n"
    revised = profile(weight ^ 1)
    assert len(admitted) == len(malformed) == len(revised)
    assert admitted != malformed and admitted != revised

    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "profile.folded"
        sources = [PathSource(path=str(artifact), format="perf")]
        runtime = AnalysisRuntime(evidence_directory=Path(directory) / "store")
        decode = runtime.cpu_profiles.analyze

        def change_then_decode(*args: Any, **kwargs: Any) -> Any:
            artifact.write_text(malformed)
            try:
                return decode(*args, **kwargs)
            finally:
                artifact.write_text(admitted)

        try:
            artifact.write_text(admitted)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(runtime.cpu_profiles, "analyze", change_then_decode)
                with pytest.raises(RuntimeFailure) as failure:
                    runtime.analyze("rank_cpu_hotspots", sources, {})
                assert failure.value.code == "MISSING_OR_CHANGED_INPUT"
            artifact.write_text(malformed)
            with pytest.raises(RuntimeFailure) as invalid:
                runtime.analyze("rank_cpu_hotspots", sources, {})
            assert invalid.value.code == "DECODE_FAILURE"
            artifact.write_text(revised)
            result = runtime.analyze("rank_cpu_hotspots", sources, {})
            assert result["blocks"][1]["rows"][0]["self_samples"] == (weight ^ 1)
        finally:
            runtime.close()


@given(
    unit=st.sampled_from(("none", "seconds", "milliseconds")),
    samples=st.lists(
        st.tuples(
            st.lists(st.integers(0, 3), max_size=6),
            st.integers(0, 2**55) | st.sampled_from((0.25, 0.5, 0.75)),
        ),
        max_size=16,
    ),
)
@example(unit="none", samples=[([0, 1], 2**53 + 1), ([0, 1], 1)])
@example(unit="none", samples=[([0, 1], weight) for weight in (2**53, 0.5, 0.5, 1)])
@example(unit="milliseconds", samples=[([0, 1], 0.5), ([1], 0.25)])
def test_sampled_stack_weights_and_edges_conserve_attribution(
    unit: str,
    samples: list[tuple[list[int], int | float]],
) -> None:
    from fractions import Fraction
    from itertools import pairwise
    from tempfile import TemporaryDirectory

    from flameox.providers.cpu import CpuProfileProvider
    from flameox.source_files import NativeSource, sha256_file

    samples = [([0], 1), *samples]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "profile.json"
        document = json.dumps(
            {
                "shared": {"frames": [{"name": str(i)} for i in range(4)]},
                "profiles": [
                    {
                        "type": "sampled",
                        "unit": unit,
                        "samples": [stack for stack, _ in samples],
                        "weights": ["WEIGHTS"],
                    }
                ],
            }
        )
        # Integral weights can be encoded in any JSON number notation.
        weights = [
            str(value) + (("", ".0", "e0")[i % 3] if isinstance(value, int) else "")
            for i, (_, value) in enumerate(samples)
        ]
        path.write_text(document.replace('"WEIGHTS"', ",".join(weights)))
        digest, size = sha256_file(path)
        source = NativeSource(path, digest, size, "py-spy", None, "input")
        cpu = CpuProfileProvider()
        ranks = cpu.analyze("rank_cpu_hotspots", source, {}, max_rows=4)
        edges = cpu.analyze("inspect_cpu_callers", source, {}, max_rows=16)
    assert ranks is not None and edges is not None
    metrics = ranks.blocks[0]["values"]
    assert ranks.provider_id == "py-spy-speedscope"
    assert metrics["frame_count"] == 4
    assert metrics["weight_unit"] == ("samples" if unit == "none" else "seconds")
    assert metrics["sample_count"] == len(samples)
    assert metrics.get("unresolved_sample_count", 0) == sum(not stack for stack, _ in samples)
    weights_exact = [
        (
            stack,
            Fraction(
                weight
                if unit == "none"
                else float(Fraction(weight) / (1_000 if unit == "milliseconds" else 1))
            ),
        )
        for stack, weight in samples
    ]

    def projected(total: Fraction) -> int | float:
        return total.numerator if unit == "none" and total.denominator == 1 else float(total)

    frames = {i for stack, _ in samples for i in stack}
    expected_self = {
        i: sum((weight for stack, weight in weights_exact if stack and stack[-1] == i), Fraction())
        for i in frames
    }
    rows = ranks.blocks[1]["rows"]
    assert [row["frame_index"] for row in rows] == sorted(
        frames, key=lambda i: (-expected_self[i], str(i))
    )
    for row in rows:
        index = row["frame_index"]
        inclusive = sum((weight for stack, weight in weights_exact if index in stack), Fraction())
        assert row["self_weight"] == projected(expected_self[index])
        assert row["inclusive_weight"] == projected(inclusive)
    expected_edges = {edge for stack, _ in samples for edge in pairwise(stack)}
    assert len(edges.blocks[1]["rows"]) == len(expected_edges)
    assert {
        (row["caller_frame_index"], row["callee_frame_index"]): (row["sample_count"], row["weight"])
        for row in edges.blocks[1]["rows"]
    } == {
        edge: (
            sum(edge in pairwise(stack) for stack, _ in samples),
            projected(
                sum(
                    (weight for stack, weight in weights_exact if edge in pairwise(stack)),
                    Fraction(),
                )
            ),
        )
        for edge in expected_edges
    }


@given(ticks=st.integers(1, 10**313), fractional=st.booleans())
@settings(max_examples=16, deadline=None)
@example(ticks=1, fractional=False)
@example(ticks=10**312, fractional=False)
@example(ticks=10**313, fractional=True)
def test_speedscope_equivalent_time_units_produce_identical_rank_weights(
    ticks: int, fractional: bool
) -> None:
    from fractions import Fraction
    from tempfile import TemporaryDirectory

    from flameox.providers.cpu import CpuProfileProvider
    from flameox.source_files import NativeSource, sha256_file

    nanoseconds = ticks if fractional else ticks * 1_000
    microseconds = f"{ticks}e-3" if fractional else str(ticks)
    document = json.dumps(
        {
            "shared": {"frames": [{"name": "a"}, {"name": "z"}]},
            "profiles": [
                {"type": "sampled", "samples": [[0]], "unit": "microseconds", "weights": ["MICRO"]},
                {
                    "type": "sampled",
                    "samples": [[1]],
                    "unit": "nanoseconds",
                    "weights": [nanoseconds],
                },
            ],
        }
    )
    with TemporaryDirectory() as directory:
        profile = Path(directory) / "profile.json"
        profile.write_text(document.replace('"MICRO"', microseconds))
        digest, size = sha256_file(profile)
        source = NativeSource(profile, digest, size, "py-spy", None, "input")
        result = CpuProfileProvider().analyze("rank_cpu_hotspots", source, {}, max_rows=2)
    assert result is not None
    expected = float(Fraction(nanoseconds, 10**9))
    assert [(row["function"], row["self_weight"]) for row in result.blocks[1]["rows"]] == [
        ("a", expected),
        ("z", expected),
    ]


@pytest.mark.process
@settings(max_examples=6, deadline=None)
@given(
    times=st.lists(
        st.tuples(*(st.sampled_from((-1.0, -1e-12, -0.0, 2.0)) for _ in range(4))),
        min_size=1,
        max_size=6,
    )
)
@example(times=[(0.0, -0.0, 0.0, 2.0)])
@example(times=[(-1.0, 2.0, 0.0, -1e-12), (-1.0, -1.0, 1.0, 1.0)])
def test_pstats_timing_diagnostics_cover_unprojected_rows(
    times: list[tuple[float, float, float, float]],
) -> None:
    from flameox.runtime_contracts import RequestLimits

    caller = ("app.py", 1, "outer")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "profile.pstats"
        rows: dict[object, Any] = {caller: (1, 1, 3.0, 3.0, {caller: 1})}
        for i, (own, cumulative, edge_own, edge_cumulative) in enumerate(times):
            rows[("app.py", i + 2, "inner")] = (
                1,
                1,
                own,
                cumulative,
                {caller: (1, 1, edge_own, edge_cumulative)},
            )
        path.write_bytes(marshal.dumps(rows))
        source = PathSource(path=str(path), format="pstats")
        expected = [sum(t < 0 for t in column) for column in zip(*times, strict=True)]
        runtime = AnalysisRuntime(evidence_directory=root / "store")
        try:
            for operation in ("rank_cpu_hotspots", "inspect_cpu_callers"):
                hotspots = operation == "rank_cpu_hotspots"
                result = runtime.analyze(
                    operation,
                    [source],
                    {} if hotspots else {"function": "absent"},
                    limits=RequestLimits(max_rows=1),
                )
                metrics = result["blocks"][0]["values"]
                assert [
                    metrics[f"negative_{scope}_{field}_count"]
                    for scope in ("function", "edge")
                    for field in ("self_time", "cumulative_time")
                ] == expected
                assert any("negative" in msg for msg in result["limitations"]) == any(expected)
                assert len(result["blocks"][1]["rows"]) == int(hotspots)
        finally:
            runtime.close()
