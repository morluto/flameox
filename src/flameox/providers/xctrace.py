from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import ParseError, iterparse  # type: ignore[import-untyped]

from flameox.filesystem import open_binary
from flameox.providers.contracts import ProviderAnalysis, ProviderFailure

_MAX_TEXT_LENGTH = 2_000
_MAX_TAG_LENGTH = 500
_MAX_KEY_LENGTH = 200
_MAX_ATTRIBUTES = 32


class XctraceProvider:
    """Project bounded metadata from an xctrace table-of-contents export."""

    @staticmethod
    def analyze(path: Path, *, max_rows: int, provider_version: str) -> ProviderAnalysis:
        rows: list[dict[str, Any]] = []
        parents: list[Element] = []
        observed = 0
        fields_omitted = False
        nested_text_omitted = False
        finished: Element | None = None
        try:
            with open_binary(path) as stream:
                for event, element in iterparse(stream, events=("start", "end")):
                    if finished is not None:
                        # A child's tail may arrive in the read after its end event.
                        nested_text_omitted |= bool(finished.tail and not finished.tail.isspace())
                        finished.clear()
                        if parents:
                            parents[-1].remove(finished)
                        finished = None
                    if event == "start":
                        parents.append(element)
                        continue
                    observed += 1
                    if len(rows) < max_rows:
                        if len(element.tag) > _MAX_TAG_LENGTH:
                            fields_omitted = True
                        else:
                            attributes = {
                                key: value[:_MAX_TEXT_LENGTH]
                                for key, value in sorted(element.attrib.items())[:_MAX_ATTRIBUTES]
                                if len(key) <= _MAX_KEY_LENGTH
                            }
                            text = (element.text or "").strip()
                            fields_omitted |= (
                                len(attributes) != len(element.attrib)
                                or any(
                                    len(element.attrib[k]) > _MAX_TEXT_LENGTH for k in attributes
                                )
                                or len(text) > _MAX_TEXT_LENGTH
                            )
                            rows.append(
                                {
                                    "element": element.tag,
                                    "attributes": attributes,
                                    "text": text[:_MAX_TEXT_LENGTH] or None,
                                }
                            )
                    parents.pop()
                    finished = element
        except (LookupError, OSError, ParseError, ValueError) as error:
            raise ProviderFailure(
                "DECODE_FAILURE", "xctrace table-of-contents XML is invalid"
            ) from error
        if observed == 0:
            raise ProviderFailure("DECODE_FAILURE", "xctrace table of contents is empty")
        limitations = [
            "The table of contents describes the native trace bundle; it does not expose "
            "all recorded samples or establish causal dependence."
        ]
        if fields_omitted:
            limitations.append(
                "The XML projection omitted oversized names or excess attributes, "
                "or shortened attribute values or element text."
            )
        if nested_text_omitted:
            limitations.append("The XML projection omitted text following nested elements.")
        return ProviderAnalysis(
            provider_id="xctrace",
            provider_version=provider_version,
            blocks=[
                {"type": "metrics", "values": {"toc_element_count": observed}},
                {"type": "table", "rows": rows},
            ],
            rows_observed=observed,
            complete=observed == len(rows) and not fields_omitted and not nested_text_omitted,
            limitations=limitations,
        )
