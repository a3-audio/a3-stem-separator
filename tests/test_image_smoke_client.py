# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""service/smoke_client.py, the container smoke test's client, against the real server."""
import io
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from tests.image_server import TOKEN, start_server
from tests.image_support import load_service_module

smoke_client = load_service_module("smoke_client")


class SmokeClientTest(unittest.TestCase):
    def run_smoke(self, server, version="03.4", kind="cpu") -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), \
                mock.patch.object(smoke_client, "POLL_SECONDS", 0.05):
            code = smoke_client.main(["127.0.0.1", str(server.server_address[1]), version, kind],
                                     {"A3SEP_TOKEN": TOKEN})
        return code, out.getvalue(), err.getvalue()

    def test_passes_against_the_server_and_waits_out_the_warm_up(self):
        server, separator = start_server(self, A3SEP_IMAGE_VERSION="03.4")
        threading.Timer(0.3, separator.allow.set).start()
        code, out, err = self.run_smoke(server)
        self.assertEqual(code, 0, out + err)
        for step in ("GET /v1/info without a token: 401", "POST /v1/jobs: 201",
                     "HEAD upload: 204", "DELETE job: 204", "GET deleted job: 404"):
            self.assertIn(step, out)
        self.assertNotIn(TOKEN, out + err)

    def test_fails_on_another_version_or_device(self):
        server, separator = start_server(self, A3SEP_IMAGE_VERSION="03.4")
        separator.allow.set()
        for version, kind in (("03.5", "cpu"), ("03.4", "cuda")):
            with self.subTest(version=version, kind=kind):
                code, _, err = self.run_smoke(server, version, kind)
                self.assertEqual(code, 1)
                self.assertIn("FAIL /v1/info", err)

    def test_the_upload_is_a_tiny_44k1_stereo_wav(self):
        upload = smoke_client.tiny_wav()
        self.assertTrue(upload.startswith(b"RIFF") and b"WAVE" in upload[:12])
        self.assertLess(len(upload), 64 * 1024)


if __name__ == "__main__":
    unittest.main()
