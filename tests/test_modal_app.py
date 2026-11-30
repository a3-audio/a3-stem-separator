# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""modal_app.separate delegates to separate_local; loaded against a stand-in for the modal module."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from stemseparator import transport
from stemseparator.naming import SPACE4_NAMES
from stemseparator.remote import separate_local
from stemseparator.separator import Separation

ROOT = Path(__file__).resolve().parent.parent


class _Chain:
    """Any builder call (Image.debian_slim().apt_install()...) returns the chain itself."""

    def __getattr__(self, name):
        return lambda *args, **kwargs: self


def _fake_modal():
    module = types.ModuleType("modal")

    class App:
        def __init__(self, name):
            self.name = name

        def function(self, **kwargs):
            return lambda function: function

    module.App = App
    module.Image = _Chain()
    module.Volume = types.SimpleNamespace(from_name=lambda *args, **kwargs: mock.Mock())
    return module


def load_modal_app():
    spec = importlib.util.spec_from_file_location("modal_app_under_test", ROOT / "modal_app.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"modal": _fake_modal()}):
        spec.loader.exec_module(module)
    return module


class ModalAppTest(unittest.TestCase):
    def setUp(self):
        self.app = load_modal_app()

    def test_separate_calls_separate_local_and_encodes_its_result(self):
        stems = np.full((4, 10, 2), 0.25, dtype=np.float32)
        separation = Separation(stems, 12.5, "NVIDIA A10", 44100, -90.0, SPACE4_NAMES)
        device = object()
        with mock.patch.object(separate_local, "separate_local",
                               return_value=separation) as called, \
                mock.patch.object(separate_local, "torch_device", return_value=device) as made:
            result = self.app.separate(b"upload bytes", "space4")
        made.assert_called_once_with("cuda")
        called.assert_called_once_with(b"upload bytes", "space4", device,
                                       on_downloaded=self.app._commit_new_weights)
        decoded = transport.decode_result(result)
        np.testing.assert_array_equal(decoded.stems, stems)
        self.assertEqual((decoded.gpu_seconds, decoded.gpu, decoded.sample_rate,
                          decoded.residual_db, decoded.stem_names),
                         (12.5, "NVIDIA A10", 44100, -90.0, SPACE4_NAMES))

    def test_new_weights_are_committed_only_when_something_was_fetched(self):
        with mock.patch.object(self.app, "weights") as volume:
            self.app._commit_new_weights(False)
            volume.commit.assert_not_called()
            self.app._commit_new_weights(True)
            volume.commit.assert_called_once_with()

    def test_ping_still_answers(self):
        self.assertEqual(self.app.ping(), "ok")


if __name__ == "__main__":
    unittest.main()
