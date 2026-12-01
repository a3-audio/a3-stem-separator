# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Readers for the image's recipe files, standard library only (build.sh --check runs without
the project's dependencies)."""
import ast
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVICE = ROOT / "service"


def load_service_module(name: str):
    spec = importlib.util.spec_from_file_location(f"service_{name}", SERVICE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_constant(path: Path, name: str):
    """The literal value assigned to `name` at module level, without importing the module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(f"{name} not assigned in {path}")


@dataclass(frozen=True)
class Instruction:
    keyword: str
    arguments: str


def containerfile(path: Path = SERVICE / "Containerfile") -> list[Instruction]:
    text = path.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\\\n", " ", "\n".join(lines))
    instructions = []
    for line in joined.splitlines():
        if line.strip():
            keyword, _, arguments = line.strip().partition(" ")
            instructions.append(Instruction(keyword.upper(), " ".join(arguments.split())))
    return instructions


def env_pairs(arguments: str) -> dict[str, str]:
    return dict(pair.split("=", 1) for pair in arguments.split())


def modal_pip_pins() -> list[str]:
    """The requirement strings modal_app.py's image passes to uv_pip_install."""
    tree = ast.parse((ROOT / "modal_app.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "uv_pip_install"):
            return [ast.literal_eval(arg) for arg in node.args]
    raise KeyError("modal_app.py has no uv_pip_install")


_SPEC = re.compile(r"^(?P<name>[A-Za-z0-9._-]+)(?:\[[^\]]+\])?(?P<op>==|>=)?(?P<version>[^\s;]*)$")


def requirement(text: str) -> tuple[str, str | None, str | None]:
    """name (normalised), operator, version of a simple requirement string."""
    match = _SPEC.match(text.strip())
    if match is None:
        raise ValueError(f"not a simple requirement: {text!r}")
    name = re.sub(r"[-_.]+", "-", match["name"]).lower()
    return name, match["op"], match["version"] or None


def release(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.match(r"^[0-9]+(?:\.[0-9]+)*", version)[0].split("."))


def satisfies(version: str, op: str | None, wanted: str | None) -> bool:
    if op is None:
        return True
    if op == "==":
        return release(version) == release(wanted)
    return release(version) >= release(wanted)
