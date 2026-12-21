# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-beat curves of the four stems, on generated signals with known answers (numpy only)."""
import unittest

import numpy as np

from stemseparator.analysis import curves

SR = 22050
NAMES = ("low", "tops", "music", "vocals")


def seconds(length: float) -> int:
    return int(round(length * SR))


def tone(freq: float, length: float, level: float = 0.5) -> np.ndarray:
    t = np.arange(seconds(length)) / SR
    return level * np.sin(2 * np.pi * freq * t)


def rich_tone(freq: float, length: float) -> np.ndarray:
    """A sawtooth-like tone: eight harmonics falling at 1/k, so the octave above is strong."""
    t = np.arange(seconds(length)) / SR
    return 0.3 * sum(np.sin(2 * np.pi * k * freq * t) / k for k in range(1, 9))


def sweep(start_hz: float, end_hz: float, length: float) -> np.ndarray:
    """Exponential sine sweep; its frequency at time t is start * (end/start)^(t/length)."""
    t = np.arange(seconds(length)) / SR
    ratio = np.log(end_hz / start_hz)
    phase = 2 * np.pi * start_hz * length / ratio * (np.exp(ratio * t / length) - 1)
    return 0.5 * np.sin(phase)


def sweep_hz_at(start_hz: float, end_hz: float, length: float, t: float) -> float:
    return start_hz * (end_hz / start_hz) ** (t / length)


def clicks(times, length: float) -> np.ndarray:
    """A short decaying noise hit at each time."""
    rng = np.random.default_rng(5)
    hit = rng.standard_normal(seconds(0.01)) * np.exp(-np.arange(seconds(0.01)) / (0.002 * SR))
    out = np.zeros(seconds(length))
    for start in times:
        index = seconds(start)
        end = min(len(out), index + len(hit))
        out[index:end] += 0.5 * hit[:end - index]
    return out


def stems(**by_name) -> dict[str, np.ndarray]:
    length = max(len(audio) for audio in by_name.values())
    return {name: by_name.get(name, np.zeros(length)) for name in NAMES}


def beats(count: int, period: float = 1.0, first: float = 0.0) -> np.ndarray:
    return first + period * np.arange(count)


class ShapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = curves.beat_curves(stems(music=tone(220.0, 6.0)), SR, beats(6))

    def test_every_array_has_one_entry_per_beat(self):
        self.assertEqual(self.result["beat_count"], 6)
        self.assertEqual(set(self.result), {"beat_count", "stems"})
        for stem in self.result["stems"]:
            for key in ("level_db", "onsets", "centroid_hz", "flatness"):
                self.assertEqual(len(stem[key]), 6, (stem["name"], key))
            if stem["pitch_hz"] is not None:
                self.assertEqual(len(stem["pitch_hz"]), 6, stem["name"])

    def test_stems_in_their_order_with_roles_and_pitch_only_for_music_and_vocals(self):
        self.assertEqual([(s["name"], s["role"]) for s in self.result["stems"]],
                         [("low", "bass"), ("tops", "drums"), ("music", "music"),
                          ("vocals", "vocals")])
        self.assertEqual([s["pitch_hz"] is None for s in self.result["stems"]],
                         [True, True, False, False])

    def test_numbers_are_rounded_to_two_decimals_and_onsets_are_integers(self):
        for stem in self.result["stems"]:
            self.assertTrue(all(isinstance(n, int) for n in stem["onsets"]))
            for key in ("level_db", "centroid_hz", "flatness", "pitch_hz"):
                for value in stem[key] or []:
                    self.assertIsInstance(value, float)
                    self.assertEqual(value, round(value, 2))

    def test_no_beats_no_samples(self):
        empty = curves.beat_curves(stems(music=tone(220.0, 2.0)), SR, np.array([]))
        self.assertEqual(empty["beat_count"], 0)
        self.assertTrue(all(s["level_db"] == [] and s["onsets"] == [] for s in empty["stems"]))

    def test_beats_after_the_audio_are_silent_but_counted(self):
        result = curves.beat_curves(stems(music=tone(220.0, 4.0)), SR, beats(6))
        music = result["stems"][2]
        self.assertEqual(result["beat_count"], 6)
        self.assertEqual(music["level_db"][4:], [-120.0, -120.0])
        self.assertEqual(music["pitch_hz"][4:], [0.0, 0.0])


class SilenceTest(unittest.TestCase):
    def test_a_silent_stem_is_minus_120_db_without_onsets_brightness_noise_or_pitch(self):
        result = curves.beat_curves(stems(music=tone(220.0, 4.0)), SR, beats(4))
        vocals = result["stems"][3]
        self.assertEqual(vocals["level_db"], [-120.0] * 4)
        self.assertEqual(vocals["onsets"], [0] * 4)
        self.assertEqual(vocals["centroid_hz"], [0.0] * 4)
        self.assertEqual(vocals["flatness"], [0.0] * 4)
        self.assertEqual(vocals["pitch_hz"], [0.0] * 4)


class LevelTest(unittest.TestCase):
    def test_level_follows_the_amplitude_in_db(self):
        audio = np.concatenate([tone(440.0, 2.0, 0.5), tone(440.0, 2.0, 0.05)])
        level = curves.beat_curves(stems(music=audio), SR, beats(4))["stems"][2]["level_db"]
        self.assertAlmostEqual(level[0], level[1], delta=0.3)
        self.assertAlmostEqual(level[0] - level[3], 20.0, delta=0.5)


class OnsetDensityTest(unittest.TestCase):
    def test_click_trains_of_4_8_and_16_per_beat_count_4_8_and_16(self):
        # 60 BPM: 16 per beat is 62.5 ms apart, above the onset picker's 35 ms minimum gap.
        times = [b + k / n for n, first in ((4, 0), (8, 4), (16, 8))
                 for b in range(first, first + 4) for k in range(n)]
        result = curves.beat_curves(stems(tops=clicks(times, 12.0)), SR, beats(12))
        self.assertEqual(result["stems"][1]["onsets"], [4] * 4 + [8] * 4 + [16] * 4)

    def test_an_onset_a_little_before_its_beat_counts_in_that_beat(self):
        # The tracker's beat may sit a few ms after the attack it heard.
        times = [b - 0.012 for b in range(1, 6)]
        result = curves.beat_curves(stems(tops=clicks(times, 6.0)), SR, beats(6))
        self.assertEqual(result["stems"][1]["onsets"], [0, 1, 1, 1, 1, 1])


class BrightnessAndNoiseTest(unittest.TestCase):
    def test_a_rising_sweep_has_a_rising_centroid(self):
        result = curves.beat_curves(stems(music=sweep(200.0, 3200.0, 8.0)), SR, beats(8))
        centroid = result["stems"][2]["centroid_hz"]
        self.assertTrue(all(b > a for a, b in zip(centroid, centroid[1:])), centroid)

    def test_noise_is_flat_and_a_tone_is_not(self):
        noise = 0.3 * np.random.default_rng(1).standard_normal(seconds(4.0))
        result = curves.beat_curves(stems(music=noise, vocals=tone(330.0, 4.0)), SR, beats(4))
        self.assertTrue(all(v > 0.4 for v in result["stems"][2]["flatness"]))
        self.assertTrue(all(v < 0.05 for v in result["stems"][3]["flatness"]))
        self.assertTrue(all(0.0 <= v <= 1.0 for s in result["stems"] for v in s["flatness"]))


class PitchTest(unittest.TestCase):
    def test_a_steady_tone_gives_a_flat_pitch(self):
        result = curves.beat_curves(stems(vocals=tone(220.0, 6.0)), SR, beats(6))
        for value in result["stems"][3]["pitch_hz"]:
            self.assertAlmostEqual(value, 220.0, delta=220.0 * 0.01)

    def test_a_rich_tone_gives_its_fundamental_not_an_octave(self):
        result = curves.beat_curves(stems(music=rich_tone(110.0, 4.0)), SR, beats(4))
        for value in result["stems"][2]["pitch_hz"]:
            self.assertAlmostEqual(value, 110.0, delta=110.0 * 0.01)

    def test_a_rising_sweep_has_a_rising_pitch_near_its_frequency(self):
        result = curves.beat_curves(stems(music=sweep(110.0, 880.0, 8.0)), SR, beats(8))
        pitch = result["stems"][2]["pitch_hz"]
        self.assertTrue(all(b > a for a, b in zip(pitch, pitch[1:])), pitch)
        for beat, value in enumerate(pitch):
            expected = sweep_hz_at(110.0, 880.0, 8.0, beat + 0.5)
            self.assertAlmostEqual(value, expected, delta=expected * 0.04, msg=beat)

    def test_noise_has_no_pitch(self):
        noise = 0.3 * np.random.default_rng(2).standard_normal(seconds(4.0))
        result = curves.beat_curves(stems(vocals=noise), SR, beats(4))
        self.assertEqual(result["stems"][3]["pitch_hz"], [0.0] * 4)

    def test_pitch_outside_the_range_is_unvoiced(self):
        low = curves.beat_curves(stems(music=tone(30.0, 4.0)), SR, beats(4))
        self.assertEqual(low["stems"][2]["pitch_hz"], [0.0] * 4)


class PrintScriptTest(unittest.TestCase):
    def test_bin_curves_print_reads_four_files_and_prints_one_row_per_beat(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        import soundfile as sf
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, audio in stems(vocals=tone(220.0, 3.0)).items():
                paths.append(str(Path(folder) / f"{name}.flac"))
                sf.write(paths[-1], audio, SR)
            done = subprocess.run([sys.executable, str(root / "bin" / "curves-print"), *paths,
                                   "--bpm", "60"], capture_output=True, text=True, check=True)
        lines = done.stdout.splitlines()
        self.assertEqual(len(lines), 1 + 3)
        self.assertTrue(lines[0].startswith("beat\ttime\tlow.level_db"))
        column = lines[0].split("\t").index("vocals.pitch_hz")
        self.assertAlmostEqual(float(lines[2].split("\t")[column]), 220.0, delta=2.2)


if __name__ == "__main__":
    unittest.main()
