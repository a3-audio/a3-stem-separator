# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The analyze job's frame and interval features, on generated signals (numpy only)."""
import unittest

import numpy as np

from stemseparator.analysis import features

SR = 22050


def tone(freq: float, seconds: float = 2.0, level: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return level * np.sin(2 * np.pi * freq * t)


def bursts(period: float, seconds: float, seed: int = 3) -> np.ndarray:
    """Short mid-band noise hits every `period` seconds, the first at 0."""
    rng = np.random.default_rng(seed)
    out = np.zeros(int(seconds * SR))
    hit = rng.standard_normal(int(0.02 * SR)) * np.exp(-np.arange(int(0.02 * SR)) / (0.005 * SR))
    for start in np.arange(0, seconds - 0.03, period):
        index = int(round(start * SR))
        out[index:index + len(hit)] += 0.5 * hit
    return out


class MonoTest(unittest.TestCase):
    def test_stereo_is_averaged_and_mono_kept(self):
        stereo = np.stack([np.ones(4), np.zeros(4)], axis=1)
        np.testing.assert_allclose(features.to_mono(stereo), np.full(4, 0.5))
        np.testing.assert_allclose(features.to_mono(np.ones(4)), np.ones(4))


class FrameFeaturesTest(unittest.TestCase):
    def test_low_band_sees_a_bass_tone_and_not_a_mid_tone(self):
        bass = features.frame_features(tone(55.0), SR)
        mid = features.frame_features(tone(1000.0), SR)
        bass_db = 10 * np.log10(np.mean(bass.low_power))
        mid_db = 10 * np.log10(np.mean(mid.low_power) + 1e-20)
        self.assertGreater(bass_db - mid_db, 40.0)

    def test_centroid_follows_the_tone(self):
        for freq in (1000.0, 4000.0):
            with self.subTest(freq=freq):
                found = features.frame_features(tone(freq), SR)
                self.assertAlmostEqual(float(np.median(found.centroid_hz)), freq, delta=freq * 0.05)

    def test_frame_times_are_increasing_and_inside_the_signal(self):
        found = features.frame_features(tone(440.0, 3.0), SR)
        self.assertTrue(np.all(np.diff(found.times) > 0))
        self.assertGreaterEqual(found.times[0], 0.0)
        self.assertLessEqual(found.times[-1], 3.0)
        self.assertEqual(len(found.times), len(found.total_power))

    def test_silence_gives_finite_features(self):
        found = features.frame_features(np.zeros(SR), SR)
        for values in (found.low_power, found.total_power, found.centroid_hz, found.roll_flux):
            self.assertTrue(np.all(np.isfinite(values)))


class OnsetTest(unittest.TestCase):
    def assert_counts(self, period: float, seconds: float) -> None:
        found = features.frame_features(bursts(period, seconds), SR)
        onsets = features.pick_onsets(found.roll_flux, found.times)
        expected = len(np.arange(0, seconds - 0.03, period))
        self.assertEqual(len(onsets), expected)

    def test_quarter_notes_at_120_bpm(self):
        self.assert_counts(0.5, 4.0)

    def test_thirty_second_notes_at_120_bpm(self):
        self.assert_counts(0.0625, 2.0)

    def test_silence_has_no_onsets(self):
        found = features.frame_features(np.zeros(SR), SR)
        self.assertEqual(len(features.pick_onsets(found.roll_flux, found.times)), 0)


class IntervalTest(unittest.TestCase):
    def test_edges_close_the_last_interval_with_the_median_length(self):
        np.testing.assert_allclose(features.interval_edges(np.array([0.0, 2.0, 4.0]), 7.0),
                                   [0.0, 2.0, 4.0, 6.0])

    def test_edges_stop_at_the_end_of_the_track(self):
        np.testing.assert_allclose(features.interval_edges(np.array([0.0, 2.0, 4.0]), 5.0),
                                   [0.0, 2.0, 4.0, 5.0])

    def test_count_per_interval(self):
        counts = features.count_per_interval(np.array([0.1, 0.2, 1.5, 3.9]),
                                             np.array([0.0, 1.0, 2.0, 4.0]))
        np.testing.assert_array_equal(counts, [2, 1, 1])

    def test_mean_db_per_interval_averages_power_and_floors_silence(self):
        times = np.array([0.5, 1.5, 2.5, 3.5])
        power = np.array([1.0, 1.0, 0.0, 0.0])
        db = features.mean_db_per_interval(power, times, np.array([0.0, 2.0, 4.0]))
        self.assertAlmostEqual(db[0], 0.0)
        self.assertEqual(db[1], features.SILENCE_DB)

    def test_mean_per_interval_of_an_empty_interval_is_zero(self):
        values = features.mean_per_interval(np.array([1.0, 3.0]), np.array([0.5, 0.6]),
                                            np.array([0.0, 1.0, 2.0]))
        np.testing.assert_allclose(values, [2.0, 0.0])


class TempoTest(unittest.TestCase):
    def test_steady_beats(self):
        bpm, confidence = features.tempo_from_beats(np.arange(64) * 0.5)
        self.assertAlmostEqual(bpm, 120.0)
        self.assertAlmostEqual(confidence, 1.0)

    def test_unsteady_beats_lower_the_confidence(self):
        rng = np.random.default_rng(0)
        beats = np.cumsum(0.5 + rng.uniform(-0.15, 0.15, 64))
        bpm, confidence = features.tempo_from_beats(beats)
        self.assertLess(confidence, 0.8)
        self.assertGreater(bpm, 100.0)

    def test_too_few_beats(self):
        self.assertEqual(features.tempo_from_beats(np.array([1.0])), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
