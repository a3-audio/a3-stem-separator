# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""requirements.in, requirements.lock, modal_app.py and pyproject.toml name the same packages."""
import tomllib
import unittest

from tests.image_support import (ROOT, SERVICE, load_service_module, modal_pip_pins, requirement,
                                 satisfies)

pins = load_service_module("pins")


def lock() -> dict[str, object]:
    entries = pins.parse_lock((SERVICE / "requirements.lock").read_text(encoding="utf-8"))
    return {entry.name: entry for entry in entries}


def requirements_in() -> list[tuple[str, str | None, str | None]]:
    lines = (SERVICE / "requirements.in").read_text(encoding="utf-8").splitlines()
    return [requirement(line) for line in lines if line.strip() and not line.startswith("#")]


class LockTest(unittest.TestCase):
    def test_the_lock_is_complete(self):
        entries = list(lock().values())
        self.assertEqual(pins.lock_problems(entries), [])

    def test_the_input_holds_modal_apps_set_with_the_same_pins(self):
        modal = {name: (op, version) for name, op, version in map(requirement, modal_pip_pins())}
        wanted = {name: (op, version) for name, op, version in requirements_in()}
        for name, (op, version) in modal.items():
            with self.subTest(package=name):
                self.assertIn(name, wanted)
                if op == "==":
                    self.assertEqual(wanted[name], (op, version))
        self.assertEqual(set(wanted) - set(modal), {"mutagen", "setuptools"},
                         "only what the service needs beyond Modal's image")

    def test_every_input_is_locked_at_a_version_it_allows(self):
        locked = lock()
        for name, op, version in requirements_in():
            with self.subTest(package=name):
                self.assertIn(name, locked)
                self.assertTrue(satisfies(locked[name].version, op, version),
                                f"{name} {locked[name].version} vs {op}{version}")

    def test_pyproject_runtime_dependencies_are_locked_except_the_modal_client(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        locked = lock()
        self.assertNotIn("modal", locked, "the image carries no Modal client")
        for text in project["dependencies"]:
            name, op, version = requirement(text)
            if name == "modal":
                continue
            with self.subTest(package=name):
                self.assertIn(name, locked)
                self.assertTrue(satisfies(locked[name].version, op, version))


if __name__ == "__main__":
    unittest.main()
