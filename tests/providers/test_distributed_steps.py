from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from flameox.runtime import AnalysisRuntime
from flameox.runtime_contracts import PathSource, RequestLimits, RuntimeFailure


def _event(
    name: str, start: int, duration: int, category: str = "user_annotation"
) -> dict[str, Any]:
    return {"ph": "X", "cat": category, "name": name, "ts": start, "dur": duration}


def _source(
    path: Path, rank: int, events: list[dict[str, Any]], run: str = "private-run", world: int = 2
) -> PathSource:
    path.write_text(
        json.dumps(
            {
                "distributed_run_id": run,
                "distributedInfo": {"rank": rank, "world_size": world},
                "traceEvents": events,
            }
        )
    )
    return PathSource(path=str(path), format="pytorch")


@pytest.mark.golden
def test_step_join_observes_local_windows_not_cross_rank_clocks(tmp_path: Path) -> None:
    sources = [
        _source(
            tmp_path / "one",
            1,
            [_event("ProfilerStep#4", 10**15, 5), _event("ProfilerStep#5", 10**15 + 5, 5)],
        ),
        _source(
            tmp_path / "zero",
            0,
            [
                _event("ProfilerStep#5", 150, 5),
                _event("ProfilerStep#4", 100, 30),
                _event("gloo:all_reduce", 98, 5),
                _event("unrelated", 98, 5),
                _event("ncclDevKernel_AllReduce", 99, 15, "kernel"),
                _event("ncclKernel_AllReduce", 103, 14, "kernel"),
                _event("add", 111, 10, "kernel"),
                _event("mul", 120, 40, "kernel"),
                _event("cudaDeviceSynchronize", 118, 16, "cuda_runtime"),
                _event("cudaStreamSynchronize", 116, 6, "cuda_runtime"),
            ],
        ),
    ]
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        result = runtime.analyze("inspect_distributed_steps", sources, {})
        reversed_result = runtime.analyze("inspect_distributed_steps", sources[::-1], {})
    assert result["blocks"] == reversed_result["blocks"]
    assert result["coverage"]["complete"]
    assert "private-run" not in json.dumps(result)
    metadata = result["blocks"][0]["values"]
    assert metadata["cross_rank_clock_uncertainty_ns"] is None
    first, second = result["blocks"][1]["rows"]
    assert first["step"] == 4
    assert first["observed_longest_ranks"] == [0]
    assert first["host_span_lower_bound_ns"] == 30000
    assert first["host_span_upper_bound_ns"] is None
    assert first["observed_duration_spread_ns"] == 25000
    zero, one = first["ranks"]
    assert zero["rank"] == 0
    assert zero["nccl_kernel_ns"] == 17000
    assert zero["other_kernel_ns"] == 19000
    assert zero["gloo_annotation_ns"] == 3000
    assert zero["cuda_sync_api_ns"] == 14000
    assert zero["kernel_active_ns"] == 30000
    assert zero["kernel_active_fraction"] == 1
    assert zero["nccl_overlap_other_kernel_ns"] == 6000
    assert one["kernel_active_fraction"] is None
    assert second["observed_longest_ranks"] == [0, 1]
    assert second["ranks"][0]["kernel_active_ns"] == 5000


@settings(max_examples=60, deadline=None)
@given(
    intervals=st.lists(
        st.tuples(st.booleans(), st.integers(0, 25), st.integers(0, 15)), max_size=30
    ),
    offset=st.integers(0, 10**15),
)
def test_stream_unions_match_discrete_time_oracle(
    intervals: list[tuple[bool, int, int]], offset: int
) -> None:
    events = [_event("ProfilerStep#1", offset + 4, 7), _event("ProfilerStep#3", offset + 14, 8)]
    communication: set[int] = set()
    other: set[int] = set()
    for is_nccl, start, duration in intervals:
        (communication if is_nccl else other).update(range(start, start + duration))
        events.append(
            _event("ncclKernel_Test" if is_nccl else "add", offset + start, duration, "kernel")
        )
    with TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        source = _source(root / "trace", 0, events)
        with closing(AnalysisRuntime(evidence_directory=root / "store")) as runtime:
            result = runtime.analyze("inspect_distributed_steps", [source], {})
    assert not result["coverage"]["complete"]
    for step, window in zip(
        result["blocks"][1]["rows"], (set(range(4, 11)), set(range(14, 22))), strict=True
    ):
        assert step["missing_ranks"] == [1]
        assert step["observed_duration_spread_ns"] is None
        (row,) = step["ranks"]
        assert row["nccl_kernel_ns"] == len(communication & window) * 1000
        assert row["other_kernel_ns"] == len(other & window) * 1000
        assert row["nccl_overlap_other_kernel_ns"] == len(communication & other & window) * 1000
        active = len((communication | other) & window)
        assert row["kernel_active_ns"] == active * 1000
        assert row["kernel_active_fraction"] == (
            active / len(window) if communication or other else None
        )


def test_partial_population_survives_pagination_and_limits(tmp_path: Path) -> None:
    sources = [
        _source(tmp_path / "zero", 0, [_event(f"ProfilerStep#{i}", i, 1) for i in range(1002)]),
        _source(tmp_path / "one", 1, [_event(f"ProfilerStep#{i}", i, 1) for i in range(1001)]),
    ]
    limits = RequestLimits(max_rows=1000)
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store", limits=limits)) as runtime:
        result = runtime.analyze("inspect_distributed_steps", sources, {})
        next_page = runtime.analyze(
            "inspect_distributed_steps", sources, {}, continuation=result["continuation"]
        )
    assert result["blocks"][0]["values"]["steps_missing_ranks"] == 1
    assert result["coverage"] == {"rows_observed": 1002, "rows_returned": 1000, "complete": False}
    assert next_page["blocks"][1]["rows"][0]["step"] == 1000
    assert next_page["truncation"]["reason"] == "provider_limit"
    assert next_page["continuation"] is None
    assert not next_page["coverage"]["complete"]


@pytest.mark.parametrize(
    ("run", "rank", "world"), [("another", 1, 2), ("private-run", 0, 2), ("private-run", 1, 3)]
)
def test_mixed_runs_duplicate_ranks_and_mixed_worlds_rejected(
    tmp_path: Path, run: str, rank: int, world: int
) -> None:
    events = [_event("ProfilerStep#0", 0, 1)]
    sources = [
        _source(tmp_path / "a", 0, events),
        _source(tmp_path / "b", rank, events, run, world),
    ]
    with (
        closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime,
        pytest.raises(RuntimeFailure) as failure,
    ):
        runtime.analyze("inspect_distributed_steps", sources, {})
    assert failure.value.code == "INVALID_INPUT"


@pytest.mark.parametrize(
    "events",
    [
        [],
        [_event("ProfilerStep#1", 0, 2), _event("ProfilerStep#1", 2, 1)],
        [_event("ProfilerStep#1", 0, 2), _event("ProfilerStep#2", 1, 2)],
        [_event("ProfilerStep#no", 0, 2)],
        [_event("ProfilerStep#1", 0, 0)],
        [{**_event("ProfilerStep#1", 0, 1), "ts": 1e-30}],
        [_event("ProfilerStep#1", 0, 1), _event("test", 1, -1, "kernel")],
        [_event("ProfilerStep#1", 0, 1), {**_event("test", 1, 1, "kernel"), "ts": 0.0001}],
        [_event("ProfilerStep#1", 0, 1), {**_event("test", 1, 1, "kernel"), "ph": "B"}],
        [_event("ProfilerStep#1", 0, 1), {"ph": "X"}],
        [_event("ProfilerStep#1", 0, 1), {}],
    ],
)
def test_ambiguous_and_malformed_activity_is_rejected(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    source = _source(tmp_path / "trace", 0, events)
    with (
        closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime,
        pytest.raises(RuntimeFailure) as failure,
    ):
        runtime.analyze("inspect_distributed_steps", [source], {})
    assert failure.value.code == "DECODE_FAILURE"


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ('"rank": 0', '"rank": 1,"rank": 0'),
        ('"rank": 0', '"rank": false'),
        ('"world_size": 2', '"world_size": 33'),
        ('"distributed_run_id"', '"unrelated"'),
        ('"private-run"', '" "'),
        ('"traceEvents": [', '"traceEvents": [null,'),
        ('"traceEvents": [', '"traceEvents": {}, "unrelated": ['),
    ],
)
def test_inconsistent_metadata_fails_closed(tmp_path: Path, field: str, replacement: str) -> None:
    path = tmp_path / "trace"
    source = _source(path, 0, [_event("ProfilerStep#0", 0, 1)])
    path.write_text(path.read_text().replace(field, replacement))
    with (
        closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime,
        pytest.raises(RuntimeFailure) as failure,
    ):
        runtime.analyze("inspect_distributed_steps", [source], {})
    assert failure.value.code == "DECODE_FAILURE"


def test_fractional_chrome_timestamps_preserve_exact_ns(tmp_path: Path) -> None:
    path = tmp_path / "input"
    source = _source(
        path,
        0,
        [
            {"ph": "M", "name": "process_name"},
            _event("aten::mul", 0, 2, "cpu_op"),
            _event("ProfilerStep#0", 0, 2),
            _event("test", 1, 1, "kernel"),
        ],
    )
    path.write_text(
        path.read_text()
        .replace('"ts": 0', '"ts": 999999999999999.237')
        .replace('"ts": 1', '"ts": 1000000000000001.236')
    )
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        result = runtime.analyze("inspect_distributed_steps", [source], {})
    assert result["blocks"][1]["rows"][0]["ranks"][0]["kernel_active_ns"] == 1


def _profile_rank(rank: int, directory: Path) -> None:
    from datetime import timedelta

    import torch
    import torch.distributed as dist
    from torch.profiler import ProfilerActivity, profile, schedule

    dist.init_process_group(
        "gloo",
        init_method=(directory / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        with profile(
            activities=[ProfilerActivity.CPU],
            schedule=schedule(wait=0, warmup=1, active=2, repeat=1),
        ) as session:
            for iteration in range(3):
                if iteration == 1:
                    session.add_metadata("distributed_run_id", directory.name)
                dist.all_reduce(torch.ones(128))
                session.step()
        session.export_chrome_trace(str(directory / f"rank{rank}.json"))
    finally:
        dist.destroy_process_group()


@pytest.mark.optional
@pytest.mark.process
@pytest.mark.requires_torch
def test_two_live_gloo_ranks_export_joinable_steps(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch Gloo support is unavailable")
    torch.multiprocessing.spawn(_profile_rank, args=(tmp_path,), nprocs=2)
    sources = [PathSource(path=str(tmp_path / f"rank{i}.json"), format="pytorch") for i in range(2)]
    with closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime:
        result = runtime.analyze("inspect_distributed_steps", sources, {})
    assert result["coverage"]["complete"]
    rows = result["blocks"][1]["rows"]
    assert [row["step"] for row in rows] == [1, 2]
    assert all(row["host_span_lower_bound_ns"] > 0 for row in rows)
    assert all(rank["kernel_active_fraction"] is None for row in rows for rank in row["ranks"])
    assert all(any(rank["gloo_annotation_ns"] > 0 for rank in row["ranks"]) for row in rows)


@pytest.mark.parametrize("budget", ["_MAX_STEPS", "_MAX_INTERVALS", "_MAX_BYTES", "nesting"])
def test_oversized_inputs_reject_instead_of_returning_a_partial_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: str
) -> None:
    path = tmp_path / "trace"
    source = _source(
        path,
        0,
        [
            _event("ProfilerStep#1", 0, 2),
            _event("ProfilerStep#2", 2, 2),
            _event("a", 0, 1, "kernel"),
            _event("b", 1, 1, "kernel"),
        ],
    )
    if budget == "nesting":
        doc = json.loads(path.read_text())
        doc["ignored"] = json.loads("[" * 65 + "]" * 65)
        path.write_text(json.dumps(doc))
    else:
        monkeypatch.setattr(f"flameox.providers.pytorch_steps.{budget}", 1)
    with (
        closing(AnalysisRuntime(evidence_directory=tmp_path / "store")) as runtime,
        pytest.raises(RuntimeFailure) as failure,
    ):
        runtime.analyze("inspect_distributed_steps", [source], {})
    assert failure.value.code == "LIMIT_EXCEEDED"
