# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lint workflow: the image recipe's checks run on every push and pull request, without an image."""
import unittest

from tests import yaml_subset
from tests.image_support import ROOT

WORKFLOW = ROOT / ".github" / "workflows" / "lint.yml"


def workflow() -> dict:
    return yaml_subset.load(WORKFLOW.read_text(encoding="utf-8"))


class LintWorkflowTest(unittest.TestCase):
    def test_runs_on_pushes_and_pull_requests(self):
        self.assertEqual(workflow()["on"], {"push": {"branches": ["main"]}, "pull_request": None})

    def test_can_read_the_code_and_nothing_else(self):
        self.assertEqual(workflow()["permissions"], {"contents": "read"})

    def test_runs_the_strict_check_the_image_run_would_fail_on(self):
        steps = workflow()["jobs"]["lint"]["steps"]
        self.assertIn("service/build.sh --check --strict", [step.get("run") for step in steps])

    def test_has_shellcheck_so_the_check_cannot_skip_it(self):
        steps = workflow()["jobs"]["lint"]["steps"]
        self.assertIn("shellcheck --version", [step.get("run") for step in steps])

    def test_builds_no_image_and_pushes_nothing(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        for word in ("docker login", "build-push", "packages: write", "podman build"):
            self.assertNotIn(word, text)
