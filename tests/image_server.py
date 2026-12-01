# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The real a3sep-serve on loopback, for tests of the image's helper scripts."""
import os
import threading
import unittest
from unittest import mock

from stemseparator.service import main
from stemseparator.service.jobs import Limits
from tests.service_support import TempFolder, wait_until
from tests.test_service_main import StubSeparator

TOKEN = "PLACEHOLDER-a3sep-image-token"


def start_server(test: unittest.TestCase, separator=None, **environ):
    """Serves until the test ends; returns (server, separator). `environ` is set for the server
    (A3SEP_IMAGE_VERSION and friends) and restored afterwards."""
    separator = separator or StubSeparator()
    folder = TempFolder()
    test.addCleanup(folder.remove)
    patch = mock.patch.dict(os.environ, environ)
    patch.start()
    test.addCleanup(patch.stop)
    config = main.ServeConfig("127.0.0.1", 0, TOKEN, folder.path / "data",
                              folder.path / "weights", "cpu", Limits())
    listening = []
    thread = threading.Thread(target=main.serve, args=(config, separator, listening.append),
                              daemon=True)
    thread.start()
    wait_until(lambda: listening)
    server = listening[0]
    test.addCleanup(thread.join, 10)
    test.addCleanup(server.shutdown)
    return server, separator
