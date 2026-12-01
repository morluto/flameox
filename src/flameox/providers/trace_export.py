"""Native export commands and their accepted output layouts."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

NSYS_OPERATIONS = frozenset(
    {
        "summarize_trace",
        "summarize_trace_operations",
        "summarize_trace_lifecycle",
        "inspect_gpu_launches",
    }
)


class TraceExport(StrEnum):
    NSYS_PARQUET = "nsys"
    XCTRACE_TOC = "xcrun"

    @classmethod
    def for_projection(cls, format_name: str, operation: str) -> TraceExport | None:
        if format_name == "nsys-rep" and operation in NSYS_OPERATIONS:
            return cls.NSYS_PARQUET
        if format_name == "xctrace" and operation == "summarize_trace":
            return cls.XCTRACE_TOC
        return None

    @property
    def input_name(self) -> str:
        return "input.nsys-rep" if self is TraceExport.NSYS_PARQUET else "input.trace"

    def arguments(self, source: Path, root: Path) -> tuple[str, ...]:
        if self is TraceExport.NSYS_PARQUET:
            return (
                "export",
                "--type",
                "parquetdir",
                "--output",
                str(root / "report"),
                "--force-overwrite",
                "true",
                "--quiet",
                "true",
                str(source),
            )
        return (
            "xctrace",
            "export",
            "--input",
            str(source),
            "--toc",
            "--output",
            str(root / "toc.xml"),
        )

    def output(self, root: Path) -> Path | None:
        if self is TraceExport.NSYS_PARQUET:
            for name in ("report.parquetdir", "report"):
                candidate = root / name
                if candidate.is_dir():
                    return candidate
            return None
        toc = root / "toc.xml"
        return toc if toc.is_file() else None
