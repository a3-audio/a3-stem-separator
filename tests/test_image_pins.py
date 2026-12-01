# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""service/pins.py: is the image's lock fully hashed, and does the base name a digest?"""
import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIGEST = "sha256:" + "ab" * 32


def load_service_module(name: str):
    spec = importlib.util.spec_from_file_location(f"service_{name}", ROOT / "service" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pins = load_service_module("pins")


class ParseLockTest(unittest.TestCase):
    def test_reads_names_versions_and_hashes_across_continuations(self):
        text = ("# header\n"
                "numpy==2.5.4 \\\n"
                "    --hash=sha256:" + "1" * 64 + " \\\n"
                "    --hash=sha256:" + "2" * 64 + "\n"
                "    # via soundfile\n"
                "einx[torch]==0.4.3  # pinned in modal_app.py\n"
                "scipy\n")
        entries = pins.parse_lock(text)
        self.assertEqual([(e.name, e.version, len(e.hashes)) for e in entries],
                         [("numpy", "2.5.4", 2), ("einx", "0.4.3", 0), ("scipy", None, 0)])

    def test_names_are_normalised(self):
        entries = pins.parse_lock("PoPE_pytorch==0.2.1\nTyping.Extensions==4.16.0\n")
        self.assertEqual([e.name for e in entries], ["pope-pytorch", "typing-extensions"])

    def test_refuses_what_a_lock_must_not_hold(self):
        for line in ("numpy>=2.5", "-e .", "git+https://example.org/x.git", "torch==2.*"):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    pins.parse_lock(line + "\n")

    def test_a_hash_must_be_sha256_hex(self):
        with self.assertRaises(ValueError):
            pins.parse_lock("numpy==2.5.4 --hash=md5:abc\n")


class ProblemsTest(unittest.TestCase):
    def test_a_complete_lock_has_no_problems(self):
        entries = pins.parse_lock(f"numpy==2.5.4 --hash=sha256:{'1' * 64}\n")
        self.assertEqual(pins.lock_problems(entries), [])

    def test_every_missing_version_and_hash_is_named(self):
        entries = pins.parse_lock("numpy==2.5.4\nscipy\n")
        self.assertEqual(pins.lock_problems(entries),
                         ["numpy: no hash", "scipy: no version", "scipy: no hash"])

    def test_an_empty_lock_is_a_problem(self):
        self.assertEqual(pins.lock_problems([]), ["the lock lists no package"])

    def test_the_base_needs_a_real_digest(self):
        good = f"docker.io/library/python:3.12-slim-bookworm@{DIGEST}"
        self.assertEqual(pins.base_problems(good), [])
        for ref in ("docker.io/library/python:3.12-slim-bookworm",
                    f"docker.io/library/python:3.12-slim-bookworm@{pins.PLACEHOLDER_DIGEST}",
                    "docker.io/library/python:3.12-slim-bookworm@sha256:abc",
                    f"python@{DIGEST} ; rm -rf /"):
            with self.subTest(ref=ref):
                self.assertNotEqual(pins.base_problems(ref), [])


class MainTest(unittest.TestCase):
    def run_main(self, folder: Path, lock: str, base: str, *flags: str) -> tuple[int, str]:
        (folder / "requirements.lock").write_text(lock, encoding="utf-8")
        (folder / "base-image.ref").write_text(base + "\n", encoding="utf-8")
        out = io.StringIO()
        with redirect_stdout(out):
            code = pins.main([*flags, str(folder / "requirements.lock"),
                              str(folder / "base-image.ref")])
        return code, out.getvalue()

    def test_reports_but_passes_unless_strict(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            code, out = self.run_main(folder, "numpy==2.5.4\n", "python:3.12-slim-bookworm")
            self.assertEqual(code, 0)
            self.assertIn("numpy: no hash", out)
            self.assertIn("base image:", out)
            code, _ = self.run_main(folder, "numpy==2.5.4\n", "python:3.12-slim-bookworm",
                                    "--strict")
            self.assertEqual(code, 1)

    def test_strict_passes_when_everything_is_pinned(self):
        import tempfile
        with tempfile.TemporaryDirectory() as name:
            code, out = self.run_main(Path(name), f"numpy==2.5.4 --hash=sha256:{'1' * 64}\n",
                                      f"docker.io/library/python:3.12-slim-bookworm@{DIGEST}",
                                      "--strict")
            self.assertEqual(code, 0, out)
            self.assertIn("pins complete", out)


if __name__ == "__main__":
    unittest.main()
