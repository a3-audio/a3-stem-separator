# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""service/modal_serve.py runs the published image on Modal. Modal is not imported here: the file is read
as text, because its decorators decide whether jobs survive (one container) and where the token comes from."""
import ast
import re
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "service" / "modal_serve.py"


def keywords_of(call: ast.Call) -> dict:
    return {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}


class ModalServeTest(unittest.TestCase):
    def setUp(self):
        self.text = SOURCE.read_text()
        self.tree = ast.parse(self.text)

    def function_decorators(self) -> list[ast.expr]:
        functions = [n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef) and n.name == "serve"]
        self.assertEqual(1, len(functions))
        return functions[0].decorator_list

    def app_function_keywords(self) -> dict:
        calls = [d for d in self.function_decorators() if isinstance(d, ast.Call)
                 and ast.unparse(d.func) == "app.function"]
        self.assertEqual(1, len(calls))
        return keywords_of(calls[0])

    def test_jobs_live_in_one_process_so_there_is_exactly_one_container(self):
        self.assertEqual("1", self.app_function_keywords()["max_containers"])

    def test_the_server_is_exposed_on_its_port_and_takes_parallel_polls(self):
        names = [ast.unparse(d) for d in self.function_decorators()]
        self.assertTrue(any(n.startswith("modal.web_server(8000") for n in names), names)
        self.assertTrue(any(n.startswith("modal.concurrent(") for n in names), names)

    def test_the_token_comes_from_a_modal_secret_not_from_the_file(self):
        self.assertEqual("[secret]", self.app_function_keywords()["secrets"])
        self.assertIn('secret = modal.Secret.from_name("a3-separator")', self.text)
        self.assertIsNone(re.search(r"A3SEP_TOKEN['\"]?\s*[:=]\s*['\"]", self.text), "no literal token")

    def test_the_weights_live_on_a_volume_at_the_path_the_image_reads(self):
        keywords = self.app_function_keywords()
        self.assertEqual("{'/weights': weights}", keywords["volumes"])

    def test_the_image_is_the_published_one_named_by_the_caller_never_latest(self):
        self.assertIn("modal.Image.from_registry", self.text)
        self.assertIn('os.environ.get("A3SEP_IMAGE"', self.text)
        self.assertNotIn(":latest", self.text)

    def test_the_container_that_imports_this_file_again_finds_the_image_name(self):
        """Modal imports the file inside the container, where the caller's environment is not:
        the first deploy (2026-12-01) built, then every start failed with KeyError: 'A3SEP_IMAGE'."""
        self.assertIn('.env({"A3SEP_IMAGE": IMAGE_REF})', self.text)

    def test_a_missing_image_name_is_refused_on_the_callers_machine_with_the_command_to_use(self):
        self.assertIn("modal.is_local()", self.text)
        self.assertRegex(self.text, r"raise SystemExit\([^)]*A3SEP_IMAGE=ghcr\.io/a3-audio/a3-stem-separator:")

    def test_the_image_entrypoint_is_cleared_so_modal_can_run_its_own_command(self):
        self.assertIn(".entrypoint([])", self.text)

    def test_a_gpu_is_attached(self):
        self.assertIn("gpu", self.app_function_keywords())


if __name__ == "__main__":
    unittest.main()
