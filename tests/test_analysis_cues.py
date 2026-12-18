# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""CUE-DETR hot-cue suggestions: the recipe of ETH-DISCO/cue-detr cue_points.py in numpy, the model
and the spectrogram replaced by fakes. No torch, no librosa, no network."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from stemseparator.analysis import cues
from stemseparator.analysis.viridis import VIRIDIS
from stemseparator.remote import runner


def viridis_bytes(index: int) -> list[int]:
    """matplotlib's `(lut * 255).astype(uint8)`: truncation, not rounding."""
    return [int(channel * 255) for channel in VIRIDIS[index]]


class PaintTest(unittest.TestCase):
    def test_low_mels_at_the_bottom_and_the_range_spans_the_table(self):
        mel_db = np.array([[-80.0, -40.0], [0.0, -80.0]], dtype=np.float32)  # rows: mel 0, mel 1
        image = cues.paint(mel_db)
        self.assertEqual((image.shape, image.dtype), ((2, 2, 3), np.uint8))
        self.assertEqual(image[1, 0].tolist(), viridis_bytes(0))  # mel 0 is the bottom row
        self.assertEqual(image[0, 0].tolist(), viridis_bytes(255))  # the maximum is index 255
        self.assertEqual(image[1, 1].tolist(), viridis_bytes(128))  # 0.5 * 256 = 128

    def test_index_truncates_like_matplotlib(self):
        mel_db = np.array([[0.0, 1.0, 255.0 / 256 * 100, 100.0]], dtype=np.float32)
        image = cues.paint(mel_db)
        self.assertEqual([row.tolist() for row in image[0]],
                         [viridis_bytes(0), viridis_bytes(2), viridis_bytes(255),
                          viridis_bytes(255)])

    def test_a_flat_spectrogram_paints_index_zero(self):
        image = cues.paint(np.full((3, 4), -80.0, dtype=np.float32))
        self.assertTrue((image == np.array(viridis_bytes(0), dtype=np.uint8)).all())


class WindowTest(unittest.TestCase):
    def test_sliding_windows_of_355_frames_with_the_left_padding(self):
        image = np.full((4, 1000, 3), 200, dtype=np.uint8)
        segments, borders = cues.windows(image)
        step = 355 * (1 - 0.75)
        self.assertEqual(len(segments), int(np.floor((1000 + 266) / step)))  # 14
        self.assertEqual(borders[:3], [-266, int(np.floor(step)) - 266, int(np.floor(2 * step)) - 266])
        self.assertTrue(all(segment.shape == (4, 355, 3) for segment in segments))

    def test_padding_ramps_up_from_zero_on_the_left_and_down_to_zero_on_the_right(self):
        image = np.full((2, 500, 3), 200, dtype=np.uint8)
        segments, borders = cues.windows(image)
        first, last = segments[0], segments[-1]
        self.assertEqual(first[0, 0, 0], 0)
        self.assertEqual(first[0, 266, 0], 200)  # the image starts after 266 padded frames
        self.assertTrue((np.diff(first[0, :267, 0].astype(int)) >= 0).all())
        self.assertGreater(borders[-1] + 355, 500)
        self.assertEqual(last[0, -1, 0], 0)

    def test_a_window_inside_is_a_plain_slice(self):
        image = (np.arange(2 * 2000 * 3) % 256).astype(np.uint8).reshape(2, 2000, 3)
        segments, borders = cues.windows(image)
        inner = next(i for i, left in enumerate(borders) if left >= 0)
        left = borders[inner]
        np.testing.assert_array_equal(segments[inner], image[:, left:left + 355])


class PixelValuesTest(unittest.TestCase):
    def test_rescaled_and_normalised_with_the_detr_resnet_50_constants_channels_first(self):
        segment = np.zeros((128, 355, 3), dtype=np.uint8)
        segment[..., 0] = 255
        values = cues.pixel_values([segment, segment])
        self.assertEqual((values.shape, values.dtype), ((2, 3, 128, 355), np.float32))
        self.assertAlmostEqual(float(values[0, 0, 0, 0]), (1.0 - 0.485) / 0.229, places=5)
        self.assertAlmostEqual(float(values[1, 1, 5, 7]), -0.456 / 0.224, places=5)
        self.assertAlmostEqual(float(values[1, 2, 5, 7]), -0.406 / 0.225, places=5)


class DetectionsTest(unittest.TestCase):
    def test_box_centres_in_frames_with_the_score_of_the_cue_class(self):
        # two windows, two queries each; logits: [cue, no-object]
        logits = np.array([[[2.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [3.0, 0.0]]], dtype=np.float32)
        # pred_boxes: (cx, cy, w, h), normalised to the 355 x 128 window
        boxes = np.array([[[0.5, 0.5, 0.1, 1.0], [0.1, 0.5, 0.02, 1.0]],
                          [[0.21, 0.5, 0.05, 1.0], [0.9, 0.5, 0.1, 1.0]]], dtype=np.float32)
        positions, scores = cues.detections(logits, boxes, borders=[-266, -178])
        softmax = lambda a, b: np.exp(a) / (np.exp(a) + np.exp(b))
        expected = sorted([(int(np.floor(0.5 * 355)) - 266, softmax(2.0, 0.0)),
                           (int(np.floor(0.1 * 355)) - 266, 0.5),
                           (int(np.floor(0.21 * 355)) - 178, softmax(0.0, 1.0)),
                           (int(np.floor(0.9 * 355)) - 178, softmax(3.0, 0.0))])
        self.assertEqual(positions.tolist(), [p for p, _ in expected])
        np.testing.assert_allclose(scores, [s for _, s in expected], rtol=1e-6)

    def test_equal_positions_sort_by_score(self):
        logits = np.array([[[1.0, 0.0], [2.0, 0.0]]], dtype=np.float32)
        boxes = np.array([[[0.5, 0.5, 0.1, 1.0], [0.5, 0.5, 0.2, 1.0]]], dtype=np.float32)
        positions, scores = cues.detections(logits, boxes, borders=[0])
        self.assertEqual(positions[0], positions[1])
        self.assertLess(scores[0], scores[1])


class PeaksTest(unittest.TestCase):
    def test_local_maxima_of_the_min_max_scaled_scores_above_the_height(self):
        scores = np.array([0.5, 0.7, 0.6, 0.5, 0.66, 0.5, 0.69, 0.71, 0.5])
        # scaled: 0, 0.95, 0.48, 0, 0.76, 0, 0.90, 1.0, 0 -> maxima at 1, 4, 7; 4 is below 0.8
        self.assertEqual(cues.peaks(scores).tolist(), [1, 7])
        self.assertEqual(cues.peaks(scores, height=0.7).tolist(), [1, 4, 7])

    def test_ends_are_never_peaks_and_a_plateau_peaks_in_its_middle(self):
        self.assertEqual(cues.peaks(np.array([1.0, 0.5, 0.0, 0.9, 0.9, 0.9, 0.1, 1.0])).tolist(), [4])

    def test_no_peaks_from_flat_or_short_scores(self):
        self.assertEqual(cues.peaks(np.array([0.6, 0.6, 0.6])).tolist(), [])
        self.assertEqual(cues.peaks(np.array([0.6])).tolist(), [])
        self.assertEqual(cues.peaks(np.array([])).tolist(), [])


FRAME = 512 / 22050


def frames_at(seconds) -> np.ndarray:
    return np.round(np.asarray(seconds) / FRAME).astype(int)


class SnapTest(unittest.TestCase):
    downbeats = np.arange(0.5, 0.5 + 2.0 * 64, 2.0)  # 120 BPM, 64 bars, first downbeat 0.5 s

    def test_snapped_to_the_nearest_downbeat_with_its_bar_and_the_raw_score(self):
        found = cues.snap(frames_at([16.6, 32.4]), np.array([0.71, 0.64]), self.downbeats)
        self.assertEqual(found, [{"time": 16.5, "bar": 8, "kind": "cue", "confidence": 0.71},
                                 {"time": 32.5, "bar": 16, "kind": "cue", "confidence": 0.64}])

    def test_more_than_half_a_bar_before_the_first_or_after_the_last_downbeat_is_dropped(self):
        self.assertEqual(cues.snap(frames_at([128.0]), np.array([0.7]), self.downbeats), [])
        later = np.arange(10.5, 60.0, 2.0)
        self.assertEqual(cues.snap(frames_at([8.0]), np.array([0.7]), later), [])
        self.assertEqual([c["bar"] for c in cues.snap(frames_at([9.6]), np.array([0.7]), later)],
                         [0])

    def test_near_duplicates_within_four_bars_keep_the_stronger(self):
        times = [64.5, 66.5, 70.5, 72.5]  # bars 32, 33, 35, 36
        found = cues.snap(frames_at(times), np.array([0.6, 0.7, 0.65, 0.5]), self.downbeats)
        self.assertEqual([(c["bar"], c["confidence"]) for c in found], [(33, 0.7)])

    def test_four_bars_apart_both_stay(self):
        found = cues.snap(frames_at([64.5, 72.5]), np.array([0.6, 0.7]), self.downbeats)
        self.assertEqual([c["bar"] for c in found], [32, 36])

    def test_at_most_sixteen_strongest_sorted_by_time(self):
        downbeats = np.arange(0.5, 0.5 + 2.0 * 80, 2.0)
        bars = list(range(0, 68, 4))  # 17 cues, four bars apart, the first the weakest
        times = [0.5 + 2.0 * bar for bar in bars]
        scores = np.linspace(0.5, 0.9, len(bars))
        found = cues.snap(frames_at(times), scores, downbeats)
        self.assertEqual(len(found), 16)
        self.assertEqual([c["time"] for c in found], sorted(c["time"] for c in found))
        self.assertNotIn(0, [c["bar"] for c in found])  # bar 0 was the weakest of the seventeen

    def test_no_grid_no_cues(self):
        self.assertEqual(cues.snap(frames_at([1.0]), np.array([0.9]), np.array([0.5])), [])


class FakeModel:
    """Every window: one confident query centred on frame 200 of the window, one weak query."""

    def __init__(self):
        self.batches = []

    def __call__(self, pixel_values):
        count = pixel_values.shape[0]
        self.batches.append(pixel_values.shape)
        logits = np.tile(np.array([[3.0, 0.0], [-3.0, 0.0]], dtype=np.float32), (count, 1, 1))
        boxes = np.tile(np.array([[200.5 / 355, 0.5, 0.02, 1.0], [0.1, 0.5, 0.02, 1.0]],
                                 dtype=np.float32), (count, 1, 1))
        return logits, boxes


class DetectorTest(unittest.TestCase):
    def make(self, model=None, mel=None):
        made = []

        def load(device):
            made.append(device)
            return model or FakeModel()

        detector = cues.CueDetr("cuda", load_model=load,
                                mel=mel or (lambda mono, rate: np.zeros((128, 3000), np.float32)))
        return detector, made

    def test_the_model_is_loaded_once_on_the_device_and_fed_in_batches(self):
        model = FakeModel()
        detector, made = self.make(model)
        downbeats = np.arange(0.5, 70.0, 2.0)
        detector(np.zeros(1000), 44100, np.array([]), downbeats)
        detector(np.zeros(1000), 44100, np.array([]), downbeats)
        self.assertEqual(made, ["cuda"])
        windows = int(np.floor((3000 + 266) / (355 * 0.25)))
        first = model.batches[:len(model.batches) // 2]
        self.assertEqual(sum(shape[0] for shape in first), windows)
        self.assertTrue(all(shape[1:] == (3, 128, 355) and shape[0] <= cues.BATCH
                            for shape in first))

    def test_the_result_follows_the_contract(self):
        detector, _ = self.make()
        found = detector(np.zeros(1000), 44100, np.array([]), np.arange(0.5, 70.0, 2.0))
        self.assertTrue(found)
        for cue in found:
            self.assertEqual(set(cue), {"time", "bar", "kind", "confidence"})
            self.assertIsInstance(cue["bar"], int)
        self.assertEqual([c["time"] for c in found], sorted(c["time"] for c in found))

    def test_the_mel_gets_the_mono_mix_and_its_rate(self):
        seen = []

        def mel(mono, rate):
            seen.append((mono.shape, rate))
            return np.zeros((128, 500), np.float32)

        detector, _ = self.make(mel=mel)
        detector(np.zeros(4410), 44100, np.array([]), np.arange(0.5, 10.0, 2.0))
        self.assertEqual(seen, [((4410,), 44100)])


class WeightsTest(unittest.TestCase):
    def test_the_files_are_pinned_to_a_revision_with_sha256(self):
        self.assertRegex(cues.REVISION, r"^[0-9a-f]{40}$")
        names = [Path(f.url).name for f in cues.FILES]
        self.assertEqual(names, ["config.json", "model.safetensors"])
        for pinned in cues.FILES:
            self.assertTrue(pinned.url.startswith(
                f"https://huggingface.co/disco-eth/cue-detr/resolve/{cues.REVISION}/"))
            self.assertRegex(pinned.sha256, r"^[0-9a-f]{64}$")
        self.assertIn("MIT", cues.LICENCE)
        self.assertEqual(cues.LABEL, f"cue-detr@{cues.REVISION[:7]}")

    def test_fetch_puts_both_files_in_their_own_folder_once(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source"
            source.mkdir()
            pinned = []
            for name in ("config.json", "model.safetensors"):
                (source / name).write_bytes(name.encode())
                pinned.append(runner.Checkpoint((source / name).as_uri(),
                                                hashlib.sha256(name.encode()).hexdigest()))
            weights = Path(folder) / "weights"
            with mock.patch.dict(runner.os.environ, {runner.WEIGHTS_DIR_ENV: str(weights)}), \
                    mock.patch.object(cues, "FILES", tuple(pinned)):
                self.assertFalse(cues.weights_ready())
                path, downloaded = cues.fetch_weights()
                self.assertTrue(downloaded)
                self.assertEqual(path, weights / "cue-detr" / cues.REVISION)
                self.assertEqual((path / "model.safetensors").read_bytes(), b"model.safetensors")
                self.assertTrue(cues.weights_ready())
                self.assertFalse(cues.fetch_weights()[1])

    def test_a_wrong_hash_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "config.json"
            source.write_bytes(b"x")
            weights = Path(folder) / "weights"
            with mock.patch.dict(runner.os.environ, {runner.WEIGHTS_DIR_ENV: str(weights)}), \
                    mock.patch.object(cues, "FILES", (runner.Checkpoint(source.as_uri(), "0" * 64),)):
                with self.assertRaises(RuntimeError):
                    cues.fetch_weights()
                self.assertFalse((weights / "cue-detr" / cues.REVISION / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
