# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""a3sep-serve's configuration and start-up, a3sep-warm, and the info body against the registry."""
import io
import json
import os
import subprocess
import sys
import threading
import tomllib
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from stemseparator import cost
from stemseparator.local_separator import DeviceInfo
from stemseparator.remote import runner
from stemseparator.remote.registry import DEFAULT_MODEL_SET, MODEL_SETS, MODELS
from stemseparator.service import main
from stemseparator.service.info import ImageInfo, build_info, image_from_environment
from stemseparator.service.jobs import Limits
from tests.service_support import Client, TempFolder, fill_weights, wait_until

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "PLACEHOLDER-a3sep-test-token"


class ServeConfigTest(unittest.TestCase):
    def config(self, argv=(), **environ):
        return main.serve_config(list(argv), environ)

    def test_refuses_to_start_without_a_token(self):
        for environ in ({}, {"A3SEP_ALLOW_NO_TOKEN": "1"},
                        {"A3SEP_ALLOW_NO_TOKEN": "1", "A3SEP_BIND": "0.0.0.0"},
                        {"A3SEP_ALLOW_NO_TOKEN": "yes", "A3SEP_BIND": "127.0.0.1"},
                        {"A3SEP_TOKEN": "", "A3SEP_BIND": "127.0.0.1"}):
            with self.subTest(environ=environ):
                with self.assertRaises(main.ConfigError) as caught:
                    self.config(**environ)
                self.assertIn("A3SEP_TOKEN is not set", str(caught.exception))

    def test_no_token_only_on_loopback_and_only_when_asked(self):
        config = self.config(A3SEP_ALLOW_NO_TOKEN="1", A3SEP_BIND="127.0.0.1")
        self.assertIsNone(config.token)
        self.assertEqual(config.host, "127.0.0.1")
        self.assertIsNone(self.config(["--host", "127.0.0.1"], A3SEP_ALLOW_NO_TOKEN="1").token)

    def test_invalid_tokens_are_refused(self):
        for token in ("with space", "x" * 257, "tab\there", "ümlaut"):
            with self.subTest(token=token):
                with self.assertRaises(main.ConfigError):
                    self.config(A3SEP_TOKEN=token)
        self.assertEqual(self.config(A3SEP_TOKEN="x" * 256).token, "x" * 256)

    def test_defaults_and_environment_and_arguments(self):
        config = self.config(A3SEP_TOKEN=TOKEN)
        self.assertEqual((config.host, config.port, config.data_dir, config.weights_dir,
                          config.device, config.limits),
                         ("0.0.0.0", 8000, Path("/data"), Path("/weights"), "auto", Limits()))
        config = self.config(A3SEP_TOKEN=TOKEN, A3SEP_BIND="10.0.0.5", A3SEP_PORT="9000",
                             A3SEP_DATA_DIR="/srv/data", A3SEP_WEIGHTS_DIR="/srv/weights",
                             A3SEP_DEVICE="cpu", A3SEP_MAX_QUEUED_JOBS="2")
        self.assertEqual((config.host, config.port, str(config.data_dir), str(config.weights_dir),
                          config.device, config.limits.max_queued_jobs),
                         ("10.0.0.5", 9000, "/srv/data", "/srv/weights", "cpu", 2))
        config = self.config(["--host", "127.0.0.1", "--port", "0", "--device", "cuda",
                              "--max-queued-jobs", "0", "--data-dir", "/d", "--weights-dir", "/w"],
                             A3SEP_TOKEN=TOKEN, A3SEP_PORT="9000")
        self.assertEqual((config.host, config.port, config.device, config.limits.max_queued_jobs,
                          str(config.data_dir), str(config.weights_dir)),
                         ("127.0.0.1", 0, "cuda", 0, "/d", "/w"))

    def test_bad_numbers_and_devices_are_refused(self):
        for environ in ({"A3SEP_PORT": "x"}, {"A3SEP_DEVICE": "tpu"},
                        {"A3SEP_MAX_QUEUED_JOBS": "-1"}):
            with self.subTest(environ=environ):
                with self.assertRaises(main.ConfigError):
                    self.config(A3SEP_TOKEN=TOKEN, **environ)

    def test_serve_main_exits_2_and_never_prints_the_token(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), mock.patch.object(main, "serve") as serve:
            self.assertEqual(main.serve_main([], {"A3SEP_TOKEN": "bad token"}), 2)
            self.assertEqual(main.serve_main([], {}), 2)
        serve.assert_not_called()
        self.assertNotIn("bad token", stderr.getvalue())
        self.assertIn("A3SEP_TOKEN", stderr.getvalue())


class StubSeparator:
    def __init__(self):
        self.allow = threading.Event()

    def preflight(self):
        self.allow.wait(10)

    def device_info(self):
        return DeviceInfo("cpu", "cpu", None)

    def separate(self, audio, sample_rate, model_set, on_stage=None):
        raise AssertionError("not used here")


class ServeTest(unittest.TestCase):
    def test_serves_health_at_once_and_jobs_after_the_warm_up(self):
        folder = TempFolder()
        self.addCleanup(folder.remove)
        stale = folder.path / "data" / "a3sep-from-before"
        stale.mkdir(parents=True)
        config = main.ServeConfig("127.0.0.1", 0, TOKEN, folder.path / "data",
                                  folder.path / "weights", "cpu", Limits())
        separator = StubSeparator()
        listening = []
        with mock.patch.dict(os.environ):
            thread = threading.Thread(target=main.serve, args=(config, separator, listening.append),
                                      daemon=True)
            thread.start()
            wait_until(lambda: listening)
            server = listening[0]
            client = Client(server.server_address[1], TOKEN)
            self.assertFalse(stale.exists(), "stale job folders are removed at start")
            self.assertEqual(client.request("GET", "/v1/health", auth=False)[0], 200)
            info = json.loads(client.request("GET", "/v1/info")[2])
            self.assertEqual(info["device"], {"kind": "cpu", "name": "cpu", "memory_gb": None})
            self.assertEqual(os.environ[runner.WEIGHTS_DIR_ENV], str(folder.path / "weights"))
            body = json.dumps({"model_set": "space4", "bytes": 10, "sha256": "a" * 64,
                               "format": "wav"}).encode()
            headers = {"Content-Type": "application/json", "Idempotency-Key": f"{'a' * 64}:space4"}
            self.assertEqual(client.request("POST", "/v1/jobs", headers, body)[0], 503)
            separator.allow.set()
            wait_until(lambda: client.request("POST", "/v1/jobs", headers, body)[0] in (200, 201))
            server.shutdown()
            thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(list((folder.path / "data").iterdir()), [], "jobs are gone at exit")


class InfoTest(unittest.TestCase):
    def setUp(self):
        self.folder = TempFolder()
        self.addCleanup(self.folder.remove)
        patcher = mock.patch.dict(os.environ, {runner.WEIGHTS_DIR_ENV: str(self.folder.path)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def info(self):
        return build_info(Limits(), ImageInfo("03.4", "v03.4-0-g0"), DeviceInfo("cpu", "cpu", None))

    def test_model_sets_are_the_registry(self):
        sets = self.info()["model_sets"]
        self.assertEqual([item["name"] for item in sets], list(MODEL_SETS))
        for item in sets:
            with self.subTest(item["name"]):
                code = MODEL_SETS[item["name"]]
                self.assertEqual(item["default"], item["name"] == DEFAULT_MODEL_SET)
                self.assertEqual(item["stems"], list(code.stem_names))
                self.assertEqual(item["checkpoint_runs"], cost.checkpoint_runs(item["name"]))
                self.assertEqual(item["models"], [{"name": m, "licence": MODELS[m].licence}
                                                  for m in code.models])

    def test_weights_ready_follows_the_files(self):
        self.assertFalse(any(item["weights_ready"] for item in self.info()["model_sets"]))
        fill_weights(self.folder.path, ("htdemucs_ft",))
        ready = {item["name"]: item["weights_ready"] for item in self.info()["model_sets"]}
        self.assertEqual([name for name, value in ready.items() if value], ["htdemucs_ft"])

    def test_image_version_comes_from_the_environment(self):
        self.assertEqual(image_from_environment({}), ImageInfo("unknown", "unknown"))
        self.assertEqual(image_from_environment({"A3SEP_IMAGE_VERSION": "03.4",
                                                 "A3SEP_IMAGE_REVISION": "v03.4-1-gabc"}),
                         ImageInfo("03.4", "v03.4-1-gabc"))


class WarmTest(unittest.TestCase):
    def setUp(self):
        self.folder = TempFolder()
        self.addCleanup(self.folder.remove)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.downloads = []

    def warm(self, *argv, download=None, **environ):
        out = io.StringIO()
        code = main.warm_main(["--weights-dir", str(self.folder.path), *argv], environ,
                              download=download or self.record, out=out)
        return code, out.getvalue()

    def record(self, spec):
        self.downloads.append(next(name for name, item in MODELS.items() if item is spec))
        return True

    def test_dry_run_lists_every_file_and_fetches_nothing(self):
        code, text = self.warm("--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual(self.downloads, [])
        files = [(model, url, path) for model in MODEL_SETS["space4"].models
                 for url, path in runner.weights_files(MODELS[model])]
        for model, url, path in files:
            self.assertIn(f"fetch    {model}  {url} -> {path}\n", text)
        self.assertIn(f"{len(files)} file(s) to fetch", text)
        self.assertEqual(list(self.folder.path.iterdir()), [])

    def test_dry_run_marks_what_is_present(self):
        fill_weights(self.folder.path, ("space4",))
        code, text = self.warm("--dry-run")
        self.assertIn("0 file(s) to fetch", text)
        self.assertNotIn("fetch  ", text)

    def test_a_run_downloads_each_model_once_in_set_order(self):
        code, text = self.warm("--set", "space4", "--set", "specialist")
        self.assertEqual(code, 0)
        self.assertEqual(self.downloads, list(MODEL_SETS["space4"].models))
        self.assertEqual(os.environ[runner.WEIGHTS_DIR_ENV], str(self.folder.path))
        self.assertIn("scnet_xl_ihf: fetched", text)

    def test_all_sets(self):
        self.warm("--all")
        self.assertEqual(sorted(self.downloads),
                         sorted({m for s in MODEL_SETS.values() for m in s.models}))

    def test_a_failed_download_exits_1(self):
        def broken(spec):
            raise OSError("no network in tests")
        with redirect_stderr(io.StringIO()) as stderr:
            code, _ = self.warm(download=broken)
        self.assertEqual(code, 1)
        self.assertIn("download failed", stderr.getvalue())

    def test_an_unknown_set_exits_2(self):
        with redirect_stderr(io.StringIO()):
            self.assertEqual(self.warm("--set", "space5")[0], 2)
        self.assertEqual(self.downloads, [])

    def test_the_default_download_is_the_runner(self):
        self.assertIs(main.warm_main.__defaults__[0], runner.download_missing)


class PackagingTest(unittest.TestCase):
    def test_console_scripts_and_no_new_dependencies(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        scripts = project["scripts"]
        self.assertEqual(scripts["a3sep-serve"], "stemseparator.service.main:serve_entry")
        self.assertEqual(scripts["a3sep-warm"], "stemseparator.service.main:warm_entry")
        self.assertEqual(project["dependencies"],
                         ["numpy>=2.5", "soundfile>=0.14", "modal>=1.6", "mutagen>=1.48"])

    def test_main_imports_no_torch_and_no_modal(self):
        code = ("import stemseparator.service.main, sys; "
                "print('torch' in sys.modules or 'modal' in sys.modules)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   check=True)
        self.assertEqual(completed.stdout.strip(), "False")

    def test_the_entry_point_refuses_without_a_token(self):
        environ = {k: v for k, v in os.environ.items() if not k.startswith("A3SEP_")}
        environ["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-c", "from stemseparator.service.main import serve_entry; "
                                   "serve_entry()"], capture_output=True, text=True, env=environ)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("A3SEP_TOKEN is not set", completed.stderr)


if __name__ == "__main__":
    unittest.main()
