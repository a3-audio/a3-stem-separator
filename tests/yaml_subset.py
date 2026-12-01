# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""A strict reader for the block-style YAML subset our workflow files use, so tests can check
them without PyYAML. Supported: block mappings and sequences, plain and quoted scalars, `|` and
`|-` literal blocks, comments, `{}`/`[]`. Anything else (flow collections, anchors, tags, folded
blocks) raises Unsupported instead of being read wrongly."""
import json
import re

_KEY = re.compile(r"""^(?P<key>"[^"]*"|'[^']*'|[^\s"'#:][^:#]*?):(?:\s+(?P<rest>.*))?$""")
_ITEM_MAPPING = re.compile(r"""^("[^"]*"|'[^']*'|[A-Za-z0-9_.-]+):(\s|$)""")


class Unsupported(ValueError):
    pass


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _strip_comment(text: str) -> str:
    quote = None
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = None
        elif char in "\"'" and (index == 0 or text[index - 1] in " :-["):
            quote = char
        elif char == "#" and (index == 0 or text[index - 1] == " "):
            return text[:index].rstrip()
    return text.rstrip()


def _scalar(text: str):
    if text.startswith('"'):
        if not text.endswith('"') or len(text) < 2:
            raise Unsupported(f"unterminated string {text!r}")
        return json.loads(text)
    if text.startswith("'"):
        if not text.endswith("'") or len(text) < 2:
            raise Unsupported(f"unterminated string {text!r}")
        return text[1:-1].replace("''", "'")
    if text[:1] in "[{>&*!%@`|":
        raise Unsupported(f"unsupported YAML: {text!r}")
    if text in ("true", "false"):
        return text == "true"
    if text in ("null", "~"):
        return None
    if re.fullmatch(r"-?[0-9]+", text):
        return int(text)
    return text


class _Reader:
    def __init__(self, text: str):
        if "\t" in text:
            raise Unsupported("tab characters")
        self.lines = text.split("\n")
        self.index = 0

    def skip_blank(self) -> None:
        while self.index < len(self.lines):
            stripped = self.lines[self.index].strip()
            if stripped and not stripped.startswith("#"):
                return
            self.index += 1

    def current(self) -> str | None:
        self.skip_blank()
        return self.lines[self.index] if self.index < len(self.lines) else None

    def block(self, indent: int):
        line = self.current()
        if line is None:
            return None
        if line.strip() == "-" or line.strip().startswith("- "):
            return self.sequence(_indent(line))
        return self.mapping(_indent(line))

    def mapping(self, indent: int) -> dict:
        result = {}
        while (line := self.current()) is not None and _indent(line) >= indent:
            if _indent(line) > indent:
                raise Unsupported(f"unexpected indentation at line {self.index + 1}")
            content = line.strip()
            if content.startswith("-"):
                break
            match = _KEY.match(content)
            if match is None:
                raise Unsupported(f"not a mapping entry at line {self.index + 1}: {content!r}")
            key = _scalar(match["key"].strip())
            if key in result:
                raise Unsupported(f"duplicate key {key!r} at line {self.index + 1}")
            self.index += 1
            result[key] = self.value(_strip_comment(match["rest"] or ""), indent)
        return result

    def value(self, rest: str, indent: int):
        if rest in ("|", "|-"):
            return self.literal(indent, keep_newline=rest == "|")
        if rest == "{}":
            return {}
        if rest == "[]":
            return []
        if rest:
            return _scalar(rest)
        line = self.current()
        if line is None or _indent(line) <= indent:
            return None
        return self.block(_indent(line))

    def literal(self, indent: int, keep_newline: bool) -> str:
        collected = []
        block_indent = None
        while self.index < len(self.lines):
            line = self.lines[self.index]
            if line.strip() and _indent(line) <= indent:
                break
            if line.strip() and block_indent is None:
                block_indent = _indent(line)
            collected.append(line[block_indent:] if line.strip() else "")
            self.index += 1
        while collected and not collected[-1]:
            collected.pop()
        text = "\n".join(collected)
        return text + "\n" if keep_newline and text else text

    def sequence(self, indent: int) -> list:
        items = []
        while (line := self.current()) is not None and _indent(line) == indent:
            content = line.strip()
            if not (content == "-" or content.startswith("- ")):
                break
            after = content[1:].strip()
            if not after:
                self.index += 1
                items.append(self.block(indent + 1))
            elif _ITEM_MAPPING.match(after):
                # The item's first key sits two columns in; read it as that mapping.
                self.lines[self.index] = " " * (indent + 2) + after
                items.append(self.mapping(indent + 2))
            else:
                self.index += 1
                items.append(_scalar(_strip_comment(after)))
        return items


def load(text: str):
    reader = _Reader(text)
    result = reader.block(0)
    if reader.current() is not None:
        raise Unsupported(f"unread content at line {reader.index + 1}")
    return result
