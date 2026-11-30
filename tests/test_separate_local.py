# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The separation body shared by the Modal function and the HTTP service, with a fake device."""
import subprocess
import sys
import unittest

import numpy as np

from stemseparator import sumcheck, transport
from stemseparator.naming import SPACE4_NAMES, STEM_NAMES
from stemseparator.remote import separate_local
from stemseparator.remote.registry import MODELS
from stemseparator.remote.separate_local import (
    Device, WeightsDownloadFailed, model_stage, separate_audio)
from tests import fakes

# Every stem a registry model may be asked for; the fake returns fixed fractions of its input.
_FRACTIONS = {"drums": 0.4, "bass": 0.3, "other": 0.2, "vocals": 0.1, "kick": 0.5}


class FakeDevice:
    def __init__(self, name="FAKE GPU"):
        self.runs = []
        self.device = Device(name=name, run=self._run)

    def _run(self, spec, mix):
        model = next(name for name, item in MODELS.items() if item is spec)
        self.runs.append(model)
        return {stem: fraction * mix for stem, fraction in _FRACTIONS.items()}


class SeparateAudioTest(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.stages = []
        self.downloads = []

    def _download(self, spec):
        self.downloads.append(spec)
        return False

    def _separate(self, model_set="space4", audio=None, **kwargs):
        audio = fakes.test_signal(0.2) if audio is None else audio
        kwargs.setdefault("download", self._download)
        return separate_audio(audio, 44100, model_set, self.device.device,
                              on_stage=lambda text, progress: self.stages.append((text, progress)),
                              **kwargs)

    def test_space4_runs_the_models_in_set_order_and_names_the_stems(self):
        separation = self._separate()
        self.assertEqual(self.device.runs,
                         ["scnet_xl_ihf", "mdx23c_drumsep_6stem", "mel_roformer_kj_vocals"])
        self.assertEqual(separation.stem_names, SPACE4_NAMES)
        self.assertEqual(separation.gpu, "FAKE GPU")
        self.assertEqual(separation.sample_rate, 44100)

    def test_stems_are_stems_frames_channels_and_sum_to_the_mix(self):
        audio = fakes.test_signal(0.2)
        separation = self._separate(audio=audio)
        self.assertEqual(separation.stems.shape, (4,) + audio.shape)
        self.assertEqual(separation.stems.dtype, np.float32)
        np.testing.assert_allclose(separation.stems.sum(axis=0), audio, atol=1e-5)
        self.assertEqual(separation.residual_db,
                         sumcheck.residual_db(audio, separation.stems))

    def test_stages_downloads_first_then_one_per_model_with_progress(self):
        self._separate()
        self.assertEqual(self.stages, [
            ("model 1/3 (scnet_xl_ihf): downloading weights", 0.0),
            ("model 2/3 (mdx23c_drumsep_6stem): downloading weights", 0.0),
            ("model 3/3 (mel_roformer_kj_vocals): downloading weights", 0.0),
            ("model 1/3 (scnet_xl_ihf)", 0.0),
            ("model 2/3 (mdx23c_drumsep_6stem)", 0.33),
            ("model 3/3 (mel_roformer_kj_vocals)", 0.67),
        ])

    def test_every_model_of_the_set_is_downloaded_once_before_any_run(self):
        self._separate("specialist")
        self.assertEqual(self.downloads, [MODELS["scnet_xl_ihf"], MODELS["mel_roformer_kj_vocals"]])
        self.assertEqual(self.device.runs, ["scnet_xl_ihf", "mel_roformer_kj_vocals"])

    def test_on_downloaded_hears_whether_anything_was_fetched(self):
        for fetched, expected in ((lambda spec: False, False), (lambda spec: True, True)):
            heard = []
            self._separate("specialist", download=fetched, on_downloaded=heard.append)
            self.assertEqual(heard, [expected])

    def test_a_failed_download_names_the_model_and_is_transient(self):
        def broken(spec):
            raise OSError("connection reset")
        with self.assertRaises(WeightsDownloadFailed) as caught:
            self._separate(download=broken)
        self.assertEqual(str(caught.exception), "could not download the weights for scnet_xl_ihf")
        self.assertTrue(caught.exception.transient)
        self.assertEqual(self.device.runs, [])

    def test_a_stage_callback_that_raises_stops_before_the_next_model(self):
        class Stop(Exception):
            pass

        def stop_at_second_model(text, progress):
            if text == "model 2/3 (mdx23c_drumsep_6stem)":
                raise Stop
        with self.assertRaises(Stop):
            separate_audio(fakes.test_signal(0.1), 44100, "space4", self.device.device,
                           on_stage=stop_at_second_model, download=self._download)
        self.assertEqual(self.device.runs, ["scnet_xl_ihf"])

    def test_unknown_model_set_is_refused_before_anything_runs(self):
        with self.assertRaises(ValueError) as caught:
            self._separate("space5")
        self.assertIn("unknown model set 'space5'", str(caught.exception))
        self.assertEqual((self.downloads, self.device.runs), ([], []))

    def test_averaged_set_names_are_the_demucs_order(self):
        self.assertEqual(self._separate("ensemble4").stem_names, STEM_NAMES)


class SeparateLocalTest(unittest.TestCase):
    def test_decodes_the_upload_bytes_and_separates(self):
        device = FakeDevice()
        audio = fakes.test_signal(0.2)
        upload = transport.encode_upload(audio, 44100)
        separation = separate_local.separate_local(upload, "specialist", device.device,
                                                   download=lambda spec: False)
        self.assertEqual(separation.stems.shape[1:], audio.shape)
        self.assertGreaterEqual(separation.gpu_seconds, 0.0)


class ModelStageTest(unittest.TestCase):
    def test_progress_counts_checkpoint_runs_before_the_model(self):
        self.assertEqual(model_stage("space4", "scnet_xl_ihf"), ("model 1/3 (scnet_xl_ihf)", 0.0))
        self.assertEqual(model_stage("space4", "mel_roformer_kj_vocals"),
                         ("model 3/3 (mel_roformer_kj_vocals)", 0.67))
        # htdemucs_ft is one model with four checkpoints: one stage, progress 0.
        self.assertEqual(model_stage("htdemucs_ft", "htdemucs_ft"),
                         ("model 1/1 (htdemucs_ft)", 0.0))


class ImportTest(unittest.TestCase):
    def test_importing_does_not_import_torch_or_modal(self):
        code = ("import stemseparator.remote.separate_local, sys; "
                "print('modal' in sys.modules or 'torch' in sys.modules)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   check=True)
        self.assertEqual(completed.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
