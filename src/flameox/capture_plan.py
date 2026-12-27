"""Admit capture arguments and derive the execution schedule before binding any program."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import cast

from flameox.runtime_contracts import (
    CAPTURE_PROVIDER_CONTRACTS,
    MAX_CAPTURE_ENVIRONMENT_ENTRIES,
    MAX_INPUTS,
    OPERATION_BY_NAME,
    BenchmarkSummaryArguments,
    CaptureArguments,
    CaptureTarget,
    CpuHotspotArguments,
    ExperimentCase,
    ExperimentDesign,
    RequestLimits,
    RuntimeFailure,
    compatible_capture_providers,
)


@dataclass(frozen=True, slots=True)
class CapturePlan:
    target: CaptureTarget
    capture_arguments: CaptureArguments
    limits: RequestLimits
    sequence: tuple[tuple[int, int, ExperimentCase], ...]
    case_environments: dict[str, dict[str, str]]


def capture_sequence(
    experiment: ExperimentDesign | None,
) -> tuple[tuple[int, int, ExperimentCase], ...]:
    if experiment is None:
        return ((1, 1, ExperimentCase(name="single")),)
    sequence: list[tuple[int, int, ExperimentCase]] = []
    for block in range(1, experiment.blocks + 1):
        cases = list(experiment.cases)
        seed = experiment.seed + block - 1
        # Random treats integer seeds with the same magnitude identically. Preserve the
        # historical nonnegative sequence and give negative seeds distinct seed material.
        random.Random(str(seed) if seed < 0 else seed).shuffle(cases)
        for case in cases:
            sequence.append((len(sequence) + 1, block, case))
    return tuple(sequence)


def plan_capture(
    target: CaptureTarget,
    operation: str,
    *,
    experiment: ExperimentDesign | None,
    limits: RequestLimits | None,
    server_limits: RequestLimits,
) -> CapturePlan:
    selected_limits = limits.lowered_against(server_limits) if limits else server_limits
    spec = OPERATION_BY_NAME.get(operation)
    if spec is None:
        raise RuntimeFailure(
            "UNKNOWN_OPERATION",
            f"Unknown operation: {operation}",
            details={
                "requested_operation": operation,
                "available_operations": sorted(OPERATION_BY_NAME),
                "recovery": "Run `flameox mcp inspect` to select an operation.",
            },
        )
    contract = CAPTURE_PROVIDER_CONTRACTS.get(target.provider_id)
    if contract is None:
        raise RuntimeFailure(
            "UNKNOWN_OPERATION",
            f"Unknown capture provider: {target.provider_id}",
            details={
                "requested_provider": target.provider_id,
                "available_capture_providers": sorted(CAPTURE_PROVIDER_CONTRACTS),
                "recovery": (
                    "Inspect compatible provider variants with "
                    "`flameox mcp inspect --tool TOOL_NAME`."
                ),
            },
        )
    capture_arguments = cast(
        CaptureArguments,
        contract.argument_model.model_validate(target.capture_arguments, strict=True),
    )
    analysis_arguments = spec.model.model_validate(target.analysis_arguments, strict=True)
    output_formats = {artifact.format for artifact in contract.artifacts}
    compatible_provider_ids = [contract.id for contract in compatible_capture_providers(spec)]
    if target.provider_id not in compatible_provider_ids:
        raise RuntimeFailure(
            "UNSUPPORTED_FORMAT",
            (f"Capture provider {target.provider_id!r} cannot feed spec {operation!r}."),
            details={
                "provider_id": target.provider_id,
                "output_formats": sorted(output_formats),
                "operation": operation,
                "accepted_formats": list(spec.formats),
                "compatible_capture_providers": compatible_provider_ids,
            },
        )
    if isinstance(analysis_arguments, (BenchmarkSummaryArguments, CpuHotspotArguments)):
        analysis_arguments.validate_formats(output_formats)
    sequence = capture_sequence(experiment)
    if target.provider_id == "nvbench" and any(
        arg.partition("=")[0] == "--jsonbin"
        for _, _, case in sequence
        for arg in (case.argv or target.argv)[1:]
    ):
        raise RuntimeFailure(
            "INVALID_INPUT", "Remove --jsonbin from argv. Flameox supplies the NVBench output path."
        )
    source_count = len(sequence) * len(contract.artifacts)
    if source_count > MAX_INPUTS:
        raise RuntimeFailure(
            "LIMIT_EXCEEDED",
            (f"Capture would produce {source_count} analysis sources; the limit is {MAX_INPUTS}."),
        )
    spec.validate_source_count(source_count, formats=output_formats)
    if experiment is not None and not spec.supports_experiments:
        raise RuntimeFailure("INVALID_INPUT", f"{operation} does not support capture experiments.")
    case_environments = {
        case.name: target.environment | case.environment for _, _, case in sequence
    }
    if any(
        len(environment) > MAX_CAPTURE_ENVIRONMENT_ENTRIES
        for environment in case_environments.values()
    ):
        raise RuntimeFailure(
            "INVALID_INPUT",
            "merged capture environment must contain at most "
            f"{MAX_CAPTURE_ENVIRONMENT_ENTRIES} entries",
        )
    return CapturePlan(
        target=target.model_copy(
            update={"analysis_arguments": analysis_arguments.model_dump(mode="json")}
        ),
        capture_arguments=capture_arguments,
        limits=selected_limits,
        sequence=sequence,
        case_environments=case_environments,
    )
