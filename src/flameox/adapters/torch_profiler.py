"""The profiler configuration passed from a capture to the workload SDK."""

from __future__ import annotations

import json

from flameox.canonical import unique_json_object
from flameox.runtime_contracts import TorchProfilerCaptureArguments

CONFIG_ENV = "FLAMEOX_TORCH_PROFILER_CONFIG"
OUTPUT_ROOT_ENV = "FLAMEOX_TORCH_PROFILER_OUTPUT_ROOT"
_SCHEDULE_FIELDS = frozenset({"wait", "warmup", "active", "skip_first"})


def encode_config(arguments: TorchProfilerCaptureArguments) -> str:
    config = arguments.model_dump()
    schedule = {key: config.pop(key) for key in _SCHEDULE_FIELDS}
    config["mode"] = "sdk"
    config["schedule"] = {**schedule, "repeat": 1}
    return json.dumps(config, separators=(",", ":"), sort_keys=True)


def decode_config(raw: str) -> tuple[TorchProfilerCaptureArguments, int]:
    config = json.loads(raw, object_pairs_hook=unique_json_object)
    if not isinstance(config, dict) or config.pop("mode", None) != "sdk":
        raise ValueError("expected an SDK profiler configuration")
    schedule = config.pop("schedule", None)
    if not isinstance(schedule, dict):
        raise ValueError("expected a profiler schedule")
    repeat = schedule.pop("repeat", None)
    if type(repeat) is not int or repeat < 1:
        raise ValueError("expected a positive profiler cycle count")
    if (
        schedule.keys() != _SCHEDULE_FIELDS
        or config.keys() != TorchProfilerCaptureArguments.model_fields.keys() - _SCHEDULE_FIELDS
    ):
        raise ValueError("profiler configuration fields do not match the capture contract")
    return TorchProfilerCaptureArguments.model_validate({**config, **schedule}, strict=True), repeat
