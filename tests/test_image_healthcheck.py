# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""service/healthcheck.py, the image's HEALTHCHECK, against the real server on loopback."""
import os
import subprocess
import sys
import unittest

from tests.image_server import TOKEN, start_server
from tests.image_support import SERVICE

SCRIPT = SERVICE / "healthcheck.py"


class HealthcheckTest(unittest.TestCase):
    def setUp(self):
        self.server, _ = start_server(self)

    def check(self, **environ) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("A3SEP_")}
        env.update(environ)
        return subprocess.run([sys.executable, str(SCRIPT)], env=env, capture_output=True,
                              text=True, timeout=30)

    def port(self) -> str:
        return str(self.server.server_address[1])

    def test_healthy_with_the_servers_token(self):
        completed = self.check(A3SEP_TOKEN=TOKEN, A3SEP_PORT=self.port())
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_unhealthy_with_another_token_and_never_prints_it(self):
        completed = self.check(A3SEP_TOKEN="PLACEHOLDER-wrong", A3SEP_PORT=self.port())
        self.assertEqual(completed.returncode, 1)
        self.assertNotIn("PLACEHOLDER-wrong", completed.stdout + completed.stderr)
        self.assertIn("401", completed.stderr)

    def test_unhealthy_when_nothing_listens(self):
        self.server.shutdown()
        self.server.server_close()
        completed = self.check(A3SEP_TOKEN=TOKEN, A3SEP_PORT=self.port())
        self.assertEqual(completed.returncode, 1)


if __name__ == "__main__":
    unittest.main()
