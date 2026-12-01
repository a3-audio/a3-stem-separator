# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The image workflow, parsed: triggers, permissions, secrets, step order and wiring."""
import re
import unittest

from tests import yaml_subset
from tests.image_support import ROOT

WORKFLOW = ROOT / ".github" / "workflows" / "image.yml"


def workflow() -> dict:
    return yaml_subset.load(WORKFLOW.read_text(encoding="utf-8"))


def steps() -> list[dict]:
    return workflow()["jobs"]["image"]["steps"]


def step(name: str) -> dict:
    found = [s for s in steps() if s.get("name") == name]
    if len(found) != 1:
        raise KeyError(name)
    return found[0]


def position(name: str) -> int:
    return [s.get("name") for s in steps()].index(name)


class YamlSubsetTest(unittest.TestCase):
    def test_reads_mappings_sequences_and_literals(self):
        text = ('a: 1\nb:\n  - x  # comment\n  - name: "q: r"\n    run: |\n      one\n\n'
                '      two\nc: {}\nd: \'it\'\'s\'\n')
        self.assertEqual(yaml_subset.load(text),
                         {"a": 1, "b": ["x", {"name": "q: r", "run": "one\n\ntwo\n"}], "c": {},
                          "d": "it's"})

    def test_refuses_what_it_cannot_read(self):
        for text in ("a: [1, 2]\n", "a: &x 1\n", "a: >\n  b\n", "a: 1\na: 2\n", "a:\n\tb: 1\n",
                     "a: 1\n  b: 2\n"):
            with self.subTest(text=text):
                with self.assertRaises(yaml_subset.Unsupported):
                    yaml_subset.load(text)


class TriggersAndPermissionsTest(unittest.TestCase):
    def test_runs_on_v_tags_and_by_hand_only(self):
        self.assertEqual(workflow()["on"], {"push": {"tags": ["v*"]}, "workflow_dispatch": None})

    def test_permissions_are_minimal(self):
        self.assertEqual(workflow()["permissions"], {})
        jobs = workflow()["jobs"]
        self.assertEqual(list(jobs), ["image"])
        self.assertEqual(jobs["image"]["permissions"], {"contents": "read", "packages": "write"})

    def test_no_secret_but_github_token(self):
        secrets = set(re.findall(r"secrets\.([A-Za-z0-9_]+)", WORKFLOW.read_text()))
        self.assertEqual(secrets, {"GITHUB_TOKEN"})
        login = step("Log in to ghcr.io")
        self.assertIn("--password-stdin", login["run"])
        self.assertNotIn("${{", login["run"], "values reach the shell through env only")

    def test_checkout_keeps_no_credentials(self):
        checkout = step("Check out")
        self.assertFalse(checkout["with"]["persist-credentials"])
        self.assertEqual(checkout["with"]["fetch-depth"], 0)

    def test_every_action_is_pinned_or_marked(self):
        for line in WORKFLOW.read_text().splitlines():
            if "uses:" in line:
                with self.subTest(line=line.strip()):
                    self.assertTrue(re.search(r"@[0-9a-f]{40}\b", line)
                                    or "TODO(pin sha)" in line)


class BuildTest(unittest.TestCase):
    def test_build_uses_the_recipe_and_does_not_push(self):
        build = step("Build")
        self.assertTrue(build["uses"].startswith("docker/build-push-action@"))
        options = build["with"]
        self.assertEqual(options["file"], "service/Containerfile")
        self.assertEqual(options["platforms"], "linux/amd64")
        self.assertIs(options["push"], False)
        self.assertIs(options["load"], True)
        self.assertEqual(options["build-args"].splitlines(),
                         ["BASE_IMAGE=${{ steps.meta.outputs.base }}",
                          "VERSION=${{ steps.meta.outputs.version }}",
                          "REVISION=${{ github.sha }}"])

    def test_pins_are_checked_strictly_before_anything_is_built(self):
        self.assertIn("service/build.sh --check --strict", step("Pins are complete")["run"])
        self.assertLess(position("Pins are complete"), position("Build"))

    def test_disk_is_freed_before_the_build(self):
        self.assertLess(position("Free runner disk"), position("Build"))

    def test_smoke_before_login_and_publish(self):
        self.assertIn('service/smoke.sh "$IMAGE:$VERSION" "$VERSION"', step("CPU smoke test")["run"])
        self.assertLess(position("Build"), position("CPU smoke test"))
        self.assertLess(position("CPU smoke test"), position("Log in to ghcr.io"))
        self.assertLess(position("Log in to ghcr.io"), position("Publish"))
        for name in ("Log in to ghcr.io", "Publish"):
            self.assertEqual(step(name)["if"], "steps.meta.outputs.publish == 'true'")

    def test_latest_only_for_the_newest_tag(self):
        run = step("Version and tags")["run"]
        self.assertIn("git tag --list 'v*' --sort=-v:refname | head -n 1", run)
        self.assertEqual(run.count(":latest"), 1)
        latest_line = next(i for i, line in enumerate(run.splitlines()) if ":latest" in line)
        self.assertIn('[ "$newest" = "$GITHUB_REF_NAME" ]', run.splitlines()[latest_line - 1])
        self.assertIn("version=${GITHUB_REF_NAME#v}", run)

    def test_the_image_name_is_the_public_ghcr_one(self):
        self.assertEqual(workflow()["env"]["IMAGE"], "ghcr.io/a3-audio/a3-stem-separator")


if __name__ == "__main__":
    unittest.main()
