# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
import subprocess
import sys
import unittest

from stemseparator.local_separator import DeviceInfo, LocalSeparator, Probe
from stemseparator.naming import SPACE4_NAMES
from stemseparator.separator import Separator, SeparatorUnavailable
from tests import fakes
from tests.test_separate_local import FakeDevice


def probe(**overrides) -> Probe:
    values = dict(torch=True, msst=True, cuda=True, gpu_name="NVIDIA A10", gpu_memory_gb=24)
    values.update(overrides)
    return Probe(**values)


class LocalSeparatorTest(unittest.TestCase):
    def make(self, device="auto", found=None):
        self.made = []
        fake = FakeDevice("NVIDIA A10")

        def make_device(kind):
            self.made.append(kind)
            return fake.device
        return LocalSeparator(device=device, probe=lambda: found or probe(),
                              make_device=make_device, download=lambda spec: False)

    def test_is_a_separator(self):
        separator: Separator = self.make()
        self.assertTrue(callable(separator.preflight) and callable(separator.separate))

    def test_preflight_needs_torch_and_msst(self):
        for missing, text in (("torch", "torch"), ("msst", "MSST")):
            with self.subTest(missing):
                separator = self.make(found=probe(**{missing: False}))
                with self.assertRaises(SeparatorUnavailable) as caught:
                    separator.preflight()
                self.assertIn(text, str(caught.exception))

    def test_cuda_requested_without_a_gpu_is_unavailable(self):
        separator = self.make(device="cuda", found=probe(cuda=False))
        with self.assertRaises(SeparatorUnavailable) as caught:
            separator.preflight()
        self.assertIn("A3SEP_DEVICE=cpu", str(caught.exception))

    def test_auto_picks_the_gpu_when_present_and_the_cpu_otherwise(self):
        separator = self.make()
        separator.preflight()
        self.assertEqual(self.made, ["cuda"])
        self.assertEqual(separator.device_info(), DeviceInfo("cuda", "NVIDIA A10", 24))
        separator = self.make(found=probe(cuda=False, gpu_name="", gpu_memory_gb=None))
        separator.preflight()
        self.assertEqual(self.made, ["cpu"])
        self.assertEqual(separator.device_info(), DeviceInfo("cpu", "cpu", None))

    def test_device_info_before_preflight_says_what_was_asked_for(self):
        self.assertEqual(self.make(device="cpu").device_info(), DeviceInfo("cpu", "cpu", None))
        self.assertEqual(self.make(device="cuda").device_info(), DeviceInfo("cuda", "", None))

    def test_separate_runs_the_shared_body_and_reports_stages(self):
        separator = self.make()
        separator.preflight()
        stages = []
        separation = separator.separate(fakes.test_signal(0.1), 44100, "space4",
                                        on_stage=lambda text, progress: stages.append(text))
        self.assertEqual(separation.stem_names, SPACE4_NAMES)
        self.assertEqual(separation.gpu, "NVIDIA A10")
        self.assertIn("model 3/3 (mel_roformer_kj_vocals)", stages)

    def test_separate_before_preflight_runs_preflight_first(self):
        separator = self.make()
        separator.separate(fakes.test_signal(0.1), 44100, "specialist")
        self.assertEqual(self.made, ["cuda"])

    def test_unknown_device_kind_is_refused(self):
        with self.assertRaises(ValueError):
            LocalSeparator(device="tpu")

    def test_importing_does_not_import_torch(self):
        code = ("import stemseparator.local_separator, sys; print('torch' in sys.modules)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   check=True)
        self.assertEqual(completed.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
