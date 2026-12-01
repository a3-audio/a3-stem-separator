# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The image recipe read as text: what it copies, who it runs as, what it exposes and starts, and
that its pins and version labels are wired to the code. No container engine needed."""
import fnmatch
import json
import re
import tomllib
import unittest

from tests.image_support import (ROOT, SERVICE, containerfile, env_pairs, load_service_module,
                                 module_constant)

SERVICE_MAIN = ROOT / "src" / "stemseparator" / "service" / "main.py"
REGISTRY = ROOT / "src" / "stemseparator" / "remote" / "registry.py"
RUNNER = ROOT / "src" / "stemseparator" / "remote" / "runner.py"
INFO = ROOT / "src" / "stemseparator" / "service" / "info.py"
WEIGHT_SUFFIXES = (".pth", ".ckpt", ".th", ".pt", ".safetensors", ".bin", ".onnx")


def instructions(keyword: str) -> list[str]:
    return [i.arguments for i in containerfile() if i.keyword == keyword]


def stages() -> list[list]:
    """Instructions grouped by FROM; the last group is the image that ships."""
    groups = [[]]
    for instruction in containerfile():
        if instruction.keyword == "FROM":
            groups.append([])
        groups[-1].append(instruction)
    return groups[1:]


def final(keyword: str) -> list[str]:
    return [i.arguments for i in stages()[-1] if i.keyword == keyword]


def final_env() -> dict[str, str]:
    env = {}
    for arguments in final("ENV"):
        env.update(env_pairs(arguments))
    return env


def arg_default(name: str) -> str:
    for arguments in instructions("ARG"):
        key, _, value = arguments.partition("=")
        if key == name:
            return value
    raise KeyError(name)


class ContentsTest(unittest.TestCase):
    def test_no_add_and_no_weights_copied(self):
        self.assertEqual(instructions("ADD"), [])
        for arguments in instructions("COPY"):
            sources = [part for part in arguments.split()[:-1] if not part.startswith("--")]
            for source in sources:
                with self.subTest(source=source):
                    self.assertNotIn("weights", source.lower())
                    self.assertFalse(source.endswith(WEIGHT_SUFFIXES))

    def test_every_copied_file_passes_the_ignore_file(self):
        allowed = [line[1:] for line in (ROOT / ".dockerignore").read_text().splitlines()
                   if line.startswith("!")]
        self.assertIn("*", (ROOT / ".dockerignore").read_text().splitlines(),
                      "the ignore file excludes everything by default")
        for arguments in instructions("COPY"):
            if "--from=" in arguments:
                continue
            for source in arguments.split()[:-1]:
                with self.subTest(source=source):
                    self.assertTrue(any(fnmatch.fnmatch(source, pattern.rstrip("/"))
                                        for pattern in allowed), source)
                    self.assertTrue((ROOT / source).exists(), source)

    def test_weights_and_data_are_volumes_owned_by_the_service_user(self):
        volumes = json.loads(final("VOLUME")[0])
        self.assertEqual(volumes, ["/weights", "/data"])
        env = final_env()
        self.assertEqual(env["A3SEP_WEIGHTS_DIR"], "/weights")
        self.assertEqual(env["A3SEP_DATA_DIR"], "/data")
        self.assertEqual(module_constant(RUNNER, "WEIGHTS_DIR_ENV"), "A3SEP_WEIGHTS_DIR")
        self.assertEqual(module_constant(SERVICE_MAIN, "DATA_DIR_ENV"), "A3SEP_DATA_DIR")
        self.assertIn("chown a3sep:a3sep /weights /data", " ".join(final("RUN")))

    def test_msst_is_the_registrys_commit(self):
        self.assertEqual(arg_default("MSST_COMMIT"), module_constant(REGISTRY, "MSST_COMMIT"))
        self.assertEqual(arg_default("MSST_REPO"), module_constant(REGISTRY, "MSST_REPO"))
        msst_dir = module_constant(REGISTRY, "MSST_DIR")
        self.assertIn(f"--from=builder {msst_dir} {msst_dir}", final("COPY"))

    def test_the_lock_is_installed_with_hashes_and_nothing_else(self):
        runs = " ".join(instructions("RUN"))
        self.assertIn("--require-hashes --no-deps -r /tmp/requirements.lock", runs)
        self.assertNotRegex(runs, r"pip install (?!--require-hashes|--no-deps --no-build-isolation)")


class ShellcheckTest(unittest.TestCase):
    """CI runs `shellcheck -x` over service/*.sh (build.sh --check --strict); a developer machine
    without shellcheck never sees it. These cases hold what its first CI failure asked for."""
    def test_the_sourced_file_names_its_shell_and_the_variables_its_users_read(self):
        lines = (SERVICE / "engine.sh").read_text().splitlines()
        self.assertIn("# shellcheck shell=bash", lines)
        self.assertIn("# shellcheck disable=SC2034", lines)

    def test_every_script_that_sources_the_engine_file_says_where_it_is(self):
        for script in sorted(SERVICE.glob("*.sh")):
            lines = script.read_text().splitlines()
            for number, line in enumerate(lines):
                if line.startswith("source ") and "engine.sh" in line:
                    self.assertEqual("# shellcheck source=engine.sh", lines[number - 1], script.name)
                    self.assertEqual("# shellcheck source-path=SCRIPTDIR", lines[number - 2], script.name)


class RuntimeTest(unittest.TestCase):
    def test_runs_as_a_non_root_user(self):
        users = final("USER")
        self.assertEqual(len(users), 1)
        uid = users[0].split(":")[0]
        self.assertNotIn(uid, ("0", "root"))
        self.assertTrue(uid.isdigit(), "numeric, so runAsNonRoot checks can verify it")

    def test_exposes_the_documented_port(self):
        port = module_constant(SERVICE_MAIN, "DEFAULT_PORT")
        self.assertEqual(final("EXPOSE"), [str(port)])
        self.assertEqual(final_env()["A3SEP_PORT"], str(port))

    def test_entrypoint_is_a3sep_serve(self):
        self.assertEqual([json.loads(e) for e in final("ENTRYPOINT")], [["a3sep-serve"]])
        self.assertEqual(final("CMD"), [])
        scripts = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]
        self.assertIn("a3sep-serve", scripts)

    def test_healthcheck_runs_the_info_probe(self):
        healthchecks = final("HEALTHCHECK")
        self.assertEqual(len(healthchecks), 1)
        self.assertIn('CMD ["python", "/usr/local/bin/a3sep-healthcheck"]', healthchecks[0])
        self.assertIn("COPY service/healthcheck.py /usr/local/bin/a3sep-healthcheck",
                      [f"COPY {c}" for c in final("COPY")])
        self.assertIn("/v1/info", (SERVICE / "healthcheck.py").read_text())

    def test_no_token_or_secret_baked_in(self):
        env = final_env()
        self.assertNotIn("A3SEP_TOKEN", env)
        self.assertNotIn("A3SEP_ALLOW_NO_TOKEN", env)
        self.assertNotRegex((SERVICE / "Containerfile").read_text(), r"(?i)A3SEP_TOKEN=")


class PinsAndVersionTest(unittest.TestCase):
    def test_base_default_equals_the_pinned_ref(self):
        ref = (SERVICE / "base-image.ref").read_text().strip()
        self.assertEqual(arg_default("BASE_IMAGE"), ref)
        self.assertEqual(load_service_module("pins").base_problems(ref), [])
        froms = instructions("FROM")
        self.assertEqual(froms, ["${BASE_IMAGE} AS builder", "${BASE_IMAGE}"])

    def test_version_and_revision_reach_the_info_body_and_the_labels(self):
        env = final_env()
        self.assertEqual(module_constant(INFO, "IMAGE_VERSION_ENV"), "A3SEP_IMAGE_VERSION")
        self.assertEqual(module_constant(INFO, "IMAGE_REVISION_ENV"), "A3SEP_IMAGE_REVISION")
        self.assertEqual(env["A3SEP_IMAGE_VERSION"], "${VERSION}")
        self.assertEqual(env["A3SEP_IMAGE_REVISION"], "${REVISION}")
        labels = " ".join(final("LABEL"))
        self.assertIn('org.opencontainers.image.version="${VERSION}"', labels)
        self.assertIn('org.opencontainers.image.revision="${REVISION}"', labels)
        self.assertIn('org.opencontainers.image.licenses="GPL-3.0-or-later"', labels)
        self.assertIn('org.opencontainers.image.source="https://github.com/a3-audio/'
                      'a3-stem-separator"', labels)

    def test_build_sh_passes_the_version_revision_and_base(self):
        text = (SERVICE / "build.sh").read_text()
        for argument in ('"BASE_IMAGE=$(base_ref)"', '"VERSION=$version"', '"REVISION=$revision"'):
            self.assertIn(f"--build-arg {argument}", text)
        self.assertIn("--format docker", text, "podman keeps HEALTHCHECK only in docker format")


class DocsTest(unittest.TestCase):
    def test_the_run_line_matches_the_image(self):
        text = (SERVICE / "README.md").read_text(encoding="utf-8")
        run = re.search(r"^docker run .*?(?<!\\)$", text, re.M | re.S)[0]
        port = module_constant(SERVICE_MAIN, "DEFAULT_PORT")
        for part in ("--gpus all", f"-p 127.0.0.1:{port}:{port}", "-v a3sep-weights:/weights",
                     "-v a3sep-data:/data", '-e A3SEP_TOKEN="$TOKEN"',
                     "ghcr.io/a3-audio/a3-stem-separator:$VERSION"):
            self.assertIn(part, run)
        self.assertNotIn(":latest", run)
        self.assertIn("untested", text.lower())


class HeadersTest(unittest.TestCase):
    def test_every_recipe_file_has_an_spdx_header(self):
        files = [*SERVICE.glob("*.sh"), *SERVICE.glob("*.py"), SERVICE / "Containerfile",
                 SERVICE / "requirements.in", SERVICE / "requirements.lock",
                 ROOT / ".dockerignore", *(ROOT / ".github" / "workflows").glob("*.yml")]
        for path in files:
            with self.subTest(path=path.name):
                head = "\n".join(path.read_text().splitlines()[:3])
                # REUSE-IgnoreStart
                self.assertRegex(head, r"SPDX-License-Identifier: (GPL-3\.0-or-later|CC0-1\.0)")
                # REUSE-IgnoreEnd

    def test_scripts_are_executable_and_strict(self):
        for name in ("build.sh", "smoke.sh", "lock.sh", "resolve-base.sh"):
            with self.subTest(name=name):
                path = SERVICE / name
                self.assertTrue(path.stat().st_mode & 0o111, f"{name} is not executable")
                self.assertTrue(re.search(r"^set -euo pipefail$", path.read_text(), re.M))


if __name__ == "__main__":
    unittest.main()
