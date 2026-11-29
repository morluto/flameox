"""Contradictions between native kernel verdicts and their supporting evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

_MAX_EXAMPLES = 20


@dataclass(slots=True)
class KernelContradictions:
    count: int = 0
    examples: list[dict[str, str | int]] = field(default_factory=list)

    def _record(self, path: str, declared: str, derived: str, rule: str) -> None:
        self.count += 1
        if len(self.examples) < _MAX_EXAMPLES:
            self.examples.append(
                {"path": path, "declared": declared, "derived": derived, "rule": rule}
            )

    def check_child(self, path: str, parent: str, child: str, rule: str) -> None:
        if parent == "pass" and child != "pass":
            self._record(path, parent, child, rule)

    def check_metric(
        self,
        path: str,
        status: str,
        value: int | float | str | None,
        comparator: str | None,
        threshold: int | float | None,
    ) -> None:
        measured = math.inf if value == "positive_infinity" else value
        if not isinstance(measured, int | float) or threshold is None or comparator is None:
            return
        passes = measured <= threshold if comparator == "<=" else measured >= threshold
        derived = "pass" if passes else "fail"
        if status in {"pass", "fail"} and status != derived:
            self._record(path, status, derived, "numeric_comparator")

    def include(self, input_index: int, failures: KernelContradictions) -> None:
        self.count += failures.count
        self.examples.extend(
            {"input_index": input_index, **failure}
            for failure in failures.examples[: _MAX_EXAMPLES - len(self.examples)]
        )
