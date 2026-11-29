"""Token-preserving edits to JSON and JSONC client registrations."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from flameox.providers.environment import SetupFailure


@dataclass(frozen=True, slots=True)
class _JsoncProperty:
    key: str
    key_start: int
    value_start: int
    value_end: int
    has_trailing_comma: bool


_LINE_END = re.compile(r"[\n\r\u2028\u2029]")


def _is_jsonc_whitespace(character: str) -> bool:
    # JSON5 accepts U+FEFF between tokens as well as at the start of the document.
    return character.isspace() or character == "\ufeff"


def _jsonc_skip_trivia(source: str, index: int) -> int:
    while True:
        while index < len(source) and _is_jsonc_whitespace(source[index]):
            index += 1
        if source.startswith("//", index):
            newline = _LINE_END.search(source, index + 2)
            index = len(source) if newline is None else newline.end()
            continue
        if source.startswith("/*", index):
            comment_end = source.find("*/", index + 2)
            if comment_end == -1:
                raise SetupFailure("Client configuration contains an unterminated comment.")
            index = comment_end + 2
            continue
        return index


def _jsonc_string_end(source: str, index: int) -> int:
    quote = source[index]
    index += 1
    while index < len(source):
        character = source[index]
        if character == "\\":
            index += 2
        elif character == quote:
            return index + 1
        else:
            index += 1
    raise SetupFailure("Client configuration contains an unterminated string.")


def _jsonc_value_end(source: str, index: int) -> int:
    index = _jsonc_skip_trivia(source, index)
    if index == len(source):
        raise SetupFailure("Client configuration ends before a value.")
    if source[index] in "\"'":
        return _jsonc_string_end(source, index)
    if source[index] not in "[{":
        while (
            index < len(source)
            and source[index] not in ",}]"
            and not _is_jsonc_whitespace(source[index])
        ):
            if source.startswith(("//", "/*"), index):
                break
            index += 1
        return index

    closing = {"{": "}", "[": "]"}
    stack = [closing[source[index]]]
    index += 1
    while stack:
        index = _jsonc_skip_trivia(source, index)
        if index == len(source):
            raise SetupFailure("Client configuration ends before a value is complete.")
        character = source[index]
        if character in "\"'":
            index = _jsonc_string_end(source, index)
        elif character in closing:
            stack.append(closing[character])
            index += 1
        elif character == stack[-1]:
            stack.pop()
            index += 1
        else:
            index += 1
    return index


def _jsonc_object_properties(
    source: str, object_start: int, decode: Callable[[str], Any]
) -> tuple[list[_JsoncProperty], int]:
    if object_start == len(source) or source[object_start] != "{":
        raise SetupFailure("Client configuration must contain a JSON object.")
    properties: list[_JsoncProperty] = []
    index = _jsonc_skip_trivia(source, object_start + 1)
    while index < len(source) and source[index] != "}":
        key_start = index
        if source[index] in "\"'":
            key_end = _jsonc_string_end(source, index)
            key = decode(source[index:key_end])
            if not isinstance(key, str):
                raise SetupFailure("Client configuration contains an invalid property name.")
        else:
            key_end = index
            while (
                key_end < len(source)
                and source[key_end] not in ":/"
                and not _is_jsonc_whitespace(source[key_end])
            ):
                key_end += 1
            # The full document already passed JSON5 validation. Decode identifiers
            # with the same grammar, including escapes and Unicode combining marks.
            key = next(iter(decode("{" + source[index:key_end] + ":null}")))
        index = _jsonc_skip_trivia(source, key_end)
        if index == len(source) or source[index] != ":":
            raise SetupFailure("Client configuration is missing a property separator.")
        value_start = _jsonc_skip_trivia(source, index + 1)
        value_end = _jsonc_value_end(source, value_start)
        index = _jsonc_skip_trivia(source, value_end)
        has_trailing_comma = index < len(source) and source[index] == ","
        properties.append(
            _JsoncProperty(key, key_start, value_start, value_end, has_trailing_comma)
        )
        if has_trailing_comma:
            index = _jsonc_skip_trivia(source, index + 1)
        if index == len(source) or source[index] == "}":
            break
    if index == len(source) or source[index] != "}":
        raise SetupFailure("Client configuration contains an incomplete JSON object.")
    return properties, index


def _jsonc_line_indent(source: str, index: int, fallback: str) -> str:
    line_start = source.rfind("\n", 0, index) + 1
    indentation = source[line_start:index]
    return indentation if indentation.strip() == "" else fallback


def _jsonc_property_text(name: str, value: object, indent: str) -> str:
    rendered_value = json.dumps(value, ensure_ascii=False, indent=2)
    return f"{indent}{json.dumps(name)}: {rendered_value.replace(chr(10), chr(10) + indent)}"


def _jsonc_insert_property(
    source: str,
    object_end: int,
    properties: list[_JsoncProperty],
    property_text: str,
    fallback_indent: str,
) -> str:
    closing_indent = _jsonc_line_indent(source, object_end, fallback_indent)
    if properties and not properties[-1].has_trailing_comma:
        last_value_end = properties[-1].value_end
        source = f"{source[:last_value_end]},{source[last_value_end:]}"
        object_end += 1
    return f"{source[:object_end]}\n{property_text}\n{closing_indent}{source[object_end:]}"


def _updated_value(source: str, original: object, value: object) -> str:
    if type(original) is type(value) and original == value:
        return source
    if isinstance(original, list) and isinstance(value, list) and len(original) == len(value):
        # Setup and update both change tokens in existing launcher vectors. Copy the
        # separators verbatim so comments and quoting around unchanged tokens survive.
        chunks: list[str] = []
        cursor = 0
        start = _jsonc_skip_trivia(source, 1)
        for prior, replacement in zip(original, value, strict=True):
            end = _jsonc_value_end(source, start)
            chunks.extend(
                [source[cursor:start], _updated_value(source[start:end], prior, replacement)]
            )
            cursor = end
            separator = _jsonc_skip_trivia(source, end)
            start = _jsonc_skip_trivia(source, separator + 1)
        return "".join([*chunks, source[cursor:]])
    return json.dumps(value, ensure_ascii=False)


def _update_fields(
    source: str, start: int, fields: dict[str, object], indent: str, decode: Callable[[str], Any]
) -> str:
    properties, end = _jsonc_object_properties(source, start, decode)
    by_name = {item.key: item for item in properties}
    missing = [key for key in fields if key not in by_name]
    if missing:
        additions = ",\n".join(
            _jsonc_property_text(key, fields[key], indent + "  ") for key in missing
        )
        source = _jsonc_insert_property(source, end, properties, additions, indent)
    for prop in reversed(properties):
        if prop.key in fields:
            token = source[prop.value_start : prop.value_end]
            updated = _updated_value(token, decode(token), fields[prop.key])
            source = source[: prop.value_start] + updated + source[prop.value_end :]
    return source


def update_mcp_entry(
    source: str, section_name: str, entry: dict[str, object], decode: Callable[[str], Any]
) -> str:
    root_start = _jsonc_skip_trivia(source, 0)
    root_properties, root_end = _jsonc_object_properties(source, root_start, decode)
    root_indent = (
        _jsonc_line_indent(source, root_properties[0].key_start, "  ") if root_properties else "  "
    )
    section = next((item for item in root_properties if item.key == section_name), None)
    if section is None:
        entry_indent = f"{root_indent}  "
        section_value = (
            f"{{\n{_jsonc_property_text('flameox', entry, entry_indent)}\n{root_indent}}}"
        )
        return _jsonc_insert_property(
            source,
            root_end,
            root_properties,
            f"{root_indent}{json.dumps(section_name)}: {section_value}",
            "",
        )

    section_start = _jsonc_skip_trivia(source, section.value_start)
    section_properties, section_end = _jsonc_object_properties(source, section_start, decode)
    entry_indent = (
        _jsonc_line_indent(source, section_properties[0].key_start, f"{root_indent}  ")
        if section_properties
        else f"{root_indent}  "
    )
    existing = next((item for item in section_properties if item.key == "flameox"), None)
    if existing is not None:
        if source[existing.value_start] == "{":
            return _update_fields(source, existing.value_start, entry, entry_indent, decode)
        rendered_entry = json.dumps(entry, ensure_ascii=False, indent=2)
        rendered_entry = rendered_entry.replace(chr(10), chr(10) + entry_indent)
        return f"{source[: existing.value_start]}{rendered_entry}{source[existing.value_end :]}"
    return _jsonc_insert_property(
        source,
        section_end,
        section_properties,
        _jsonc_property_text("flameox", entry, entry_indent),
        root_indent,
    )
