# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Are the image's pins complete? Every locked package needs a version and a sha256 hash, and the
base image must be named by digest. Standard library only: build.sh --check runs it before any
container engine is involved.

    python3 service/pins.py [--strict] service/requirements.lock service/base-image.ref
"""
import re
import sys
from dataclasses import dataclass
from pathlib import Path

PLACEHOLDER_DIGEST = "sha256:" + "0" * 64
_REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[A-Za-z0-9,._-]+\])?"
                          r"(?:==(?P<version>[A-Za-z0-9.+!-]+))?$")
_HASH = re.compile(r"^--hash=sha256:[0-9a-f]{64}$")
_BASE = re.compile(r"^[a-z0-9.-]+(?::[0-9]+)?/[a-z0-9._/-]+:[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class LockEntry:
    name: str
    version: str | None
    hashes: tuple[str, ...]


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _logical_lines(text: str) -> list[str]:
    joined = re.sub(r"\\\n", " ", text)
    lines = []
    for line in joined.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if line:
            lines.append(line)
    return lines


def _entry(line: str) -> LockEntry:
    requirement, *options = line.split()
    match = _REQUIREMENT.match(requirement)
    if match is None:
        raise ValueError(f"not a pinned requirement: {line!r}")
    hashes = []
    for option in options:
        if not _HASH.match(option):
            raise ValueError(f"unexpected option {option!r} in {line!r}")
        hashes.append(option.removeprefix("--hash="))
    return LockEntry(normalise(match["name"]), match["version"], tuple(hashes))


def parse_lock(text: str) -> list[LockEntry]:
    return [_entry(line) for line in _logical_lines(text)]


def lock_problems(entries: list[LockEntry]) -> list[str]:
    if not entries:
        return ["the lock lists no package"]
    problems = []
    for entry in entries:
        if entry.version is None:
            problems.append(f"{entry.name}: no version")
        if not entry.hashes:
            problems.append(f"{entry.name}: no hash")
    return problems


def base_problems(ref: str) -> list[str]:
    if not _BASE.match(ref):
        return [f"base image: {ref!r} is not registry/name:tag@sha256:<64 hex>"]
    if ref.endswith(PLACEHOLDER_DIGEST):
        return ["base image: the digest is still the placeholder (run service/resolve-base.sh)"]
    return []


def main(argv: list[str]) -> int:
    strict = "--strict" in argv
    lock_path, base_path = [Path(arg) for arg in argv if arg != "--strict"]
    entries = parse_lock(lock_path.read_text(encoding="utf-8"))
    problems = lock_problems(entries) + base_problems(base_path.read_text(encoding="utf-8").strip())
    for problem in problems:
        print(problem)
    if not problems:
        print(f"pins complete: {len(entries)} packages hashed, base image by digest")
        return 0
    print(f"{len(problems)} pin problem(s) in {len(entries)} packages")
    return 1 if strict else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
