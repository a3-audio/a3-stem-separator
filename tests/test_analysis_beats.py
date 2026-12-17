# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Beat This! wrapper, with beat_this and the weights download replaced: no torch, no network."""
import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from stemseparator.analysis import beats
from stemseparator.remote import runner


class FakeAudio2Beats:
    made: list = []

    def __init__(self, checkpoint_path, device, float16=False, dbn=False):
        FakeAudio2Beats.made.append({"checkpoint_path": checkpoint_path, "device": device,
                                     "dbn": dbn})
        self.calls = []

    def __call__(self, signal, sr):
        self.calls.append((signal.shape, sr))
        return [0.5, 1.0, 1.5, 2.0], [0.5, 2.5]


def fake_beat_this() -> dict:
    package = types.ModuleType("beat_this")
    inference = types.ModuleType("beat_this.inference")
    inference.Audio2Beats = FakeAudio2Beats
    package.inference = inference
    return {"beat_this": package, "beat_this.inference": inference}


class CheckpointTest(unittest.TestCase):
    def test_the_checkpoint_is_pinned(self):
        self.assertRegex(beats.CHECKPOINT.sha256, r"^[0-9a-f]{64}$")
        self.assertTrue(beats.CHECKPOINT.url.startswith("https://"))
        self.assertTrue(beats.CHECKPOINT.url.endswith("/final0.ckpt"))
        self.assertIn("MIT", beats.LICENCE)

    def test_weights_ready_looks_in_the_weights_folder(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(runner.os.environ, {runner.WEIGHTS_DIR_ENV: folder}):
            self.assertFalse(beats.weights_ready())
            (Path(folder) / "final0.ckpt").write_bytes(b"x")
            self.assertTrue(beats.weights_ready())

    def test_fetch_downloads_with_the_pinned_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "final0.ckpt"
            source.write_bytes(b"checkpoint")
            pinned = runner.Checkpoint(source.as_uri(), hashlib.sha256(b"checkpoint").hexdigest())
            weights = Path(folder) / "weights"
            with mock.patch.dict(runner.os.environ, {runner.WEIGHTS_DIR_ENV: str(weights)}), \
                    mock.patch.object(beats, "CHECKPOINT", pinned):
                path, downloaded = beats.fetch_checkpoint()
                self.assertTrue(downloaded)
                self.assertEqual(path, weights / "final0.ckpt")
                self.assertFalse(beats.fetch_checkpoint()[1])


class TrackerTest(unittest.TestCase):
    def setUp(self):
        FakeAudio2Beats.made = []

    def test_tracker_loads_the_local_checkpoint_once_without_dbn(self):
        fetched = Path("/weights/final0.ckpt")
        with mock.patch.dict(sys.modules, fake_beat_this()), \
                mock.patch.object(beats, "fetch_checkpoint", return_value=(fetched, False)):
            tracker = beats.BeatThisTracker("cuda")
            found_beats, found_downbeats = tracker(np.zeros(44100), 44100)
            tracker(np.zeros(44100), 44100)
        self.assertEqual(FakeAudio2Beats.made, [{"checkpoint_path": str(fetched),
                                                 "device": "cuda", "dbn": False}])
        np.testing.assert_allclose(found_beats, [0.5, 1.0, 1.5, 2.0])
        np.testing.assert_allclose(found_downbeats, [0.5, 2.5])
        self.assertEqual(found_beats.dtype, np.float64)

    def test_stereo_is_mixed_down_before_tracking(self):
        with mock.patch.dict(sys.modules, fake_beat_this()), \
                mock.patch.object(beats, "fetch_checkpoint", return_value=(Path("/w/x"), False)):
            tracker = beats.BeatThisTracker("cpu")
            tracker(np.zeros((1000, 2)), 22050)
            self.assertEqual(tracker._model.calls, [((1000,), 22050)])


if __name__ == "__main__":
    unittest.main()
