# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hot-cue suggestions from CUE-DETR (ETH DISCO, ISMIR 2024), inside the image only.

Code (ETH-DISCO/cue-detr) and weights (Hugging Face disco-eth/cue-detr) are MIT; the detector is
DETR-ResNet-50 (facebook/detr-resnet-50, Apache-2.0) fine-tuned on mel spectrogram pictures.
The recipe is cue_points.py at commit d0462856 (as in the 2026-12-17 evaluation): mel spectrogram
at 22050 Hz painted with viridis, sliding windows of 355 frames at 75 % overlap, DETR, box centres,
peaks of the per-track min-max scaled scores. Two departures, both after the model:
  - its `find_peaks(distance=16)` counts entries of the sorted detection list, not bars; here
    near-duplicates are removed in bars instead (MIN_GAP_BARS on the beat tracker's downbeats);
  - the cues are snapped to the downbeats and carry the raw DETR score as confidence (the
    min-max scaled one is relative to the track).
The pre- and post-processing of DetrImageProcessor are done here in numpy, so only the model
itself comes from transformers. torch, transformers and librosa are imported on first use.
"""
from pathlib import Path
from typing import Callable

import numpy as np

from stemseparator.analysis.viridis import VIRIDIS
from stemseparator.remote import runner
from stemseparator.remote.registry import Checkpoint

NAME = "cue-detr"
REVISION = "caca89ab48f3187a98beb0fdf782e7f0626dcad2"  # disco-eth/cue-detr, 2024-08-07
LABEL = f"{NAME}@{REVISION[:7]}"
LICENCE = ("MIT (ETH-DISCO/cue-detr code and the disco-eth/cue-detr weights, ETH DISCO; "
           "fine-tuned from facebook/detr-resnet-50, Apache-2.0)")
_REPO = f"https://huggingface.co/disco-eth/cue-detr/resolve/{REVISION}"
# model.safetensors: the Hugging Face LFS oid. config.json is no LFS file: its sha256 was
# measured at this revision.
FILES = (
    Checkpoint(f"{_REPO}/config.json",
               "f83ea58534fb101f52f4cd6ca35a6daa978c8414e629f8483f2665f02f574077"),
    Checkpoint(f"{_REPO}/model.safetensors",
               "195b80f5c94e4b424b417a7c04e0aac238082c584ddcb65d01be8a97c69cadd3"),
)

SAMPLE_RATE = 22050  # librosa.load's default, which cue_points.py relies on
N_FFT = 2048
HOP = 512  # librosa's default hop: one image column
WINDOW = 355  # frames per window, the detector's training width
OVERLAP = 0.75
PADDING = 266
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # facebook/detr-resnet-50 preprocessor
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BATCH = 32  # windows per model call; DETR in eval mode treats every window on its own

# The threshold of the 2026-12-17 evaluation tables (upstream's default is 0.9): there it gave
# 7-17 cues a track on five sets, nearly all on 8/16/32-bar phrase starts.
HEIGHT = 0.8
MIN_GAP_BARS = 4
MAX_CUES = 16
SNAP_BARS = 0.5

_LUT = (np.array(VIRIDIS, dtype=np.float64) * 255).astype(np.uint8)  # matplotlib's bytes=True

ModelFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# -- weights

def model_dir() -> Path:
    return runner.weights_dir() / NAME / REVISION


def _target(pinned: Checkpoint) -> Path:
    return model_dir() / pinned.url.rsplit("/", 1)[-1]


def weights_ready() -> bool:
    return all(_target(pinned).is_file() for pinned in FILES)


def fetch_weights() -> tuple[Path, bool]:
    """(the folder from_pretrained reads, True when anything had to be downloaded)."""
    downloaded = [runner.ensure_file(pinned.url, _target(pinned), pinned.sha256)
                  for pinned in FILES]
    return model_dir(), any(downloaded)


# -- the recipe, numpy only

def paint(mel_db: np.ndarray) -> np.ndarray:
    """(mels, frames) dB -> (mels, frames, 3) uint8, low mels at the bottom, exactly the pixels of
    matplotlib's ScalarMappable(cmap='viridis') with the clim at the spectrogram's min and max."""
    flipped = np.asarray(mel_db, dtype=np.float32)[::-1]
    low, high = float(flipped.min()), float(flipped.max())
    if high == low:
        return _LUT[np.zeros(flipped.shape, dtype=int)]
    scaled = (flipped - low) / (high - low)  # float32, as matplotlib's Normalize computes it
    scaled *= len(_LUT)
    scaled[scaled == len(_LUT)] = len(_LUT) - 1
    index = np.clip(scaled.astype(int), 0, len(_LUT) - 1)
    return _LUT[index]


def windows(image: np.ndarray) -> tuple[list[np.ndarray], list[int]]:
    """Sliding windows of WINDOW columns and their left border in image columns (frames)."""
    step = WINDOW * (1 - OVERLAP)
    count = int(np.floor((image.shape[1] + PADDING) / step))
    segments, borders = [], []
    for i in range(count):
        left = int(np.floor(i * step)) - PADDING
        right = left + WINDOW
        borders.append(left)
        if left < 0:
            segment = np.pad(image[:, :right], ((0, 0), (-left, 0), (0, 0)), mode="linear_ramp")
        elif right > image.shape[1]:
            segment = image[:, left:]
            segment = np.pad(segment, ((0, 0), (0, WINDOW - segment.shape[1]), (0, 0)),
                             mode="linear_ramp")
        else:
            segment = image[:, left:right]
        segments.append(segment)
    return segments, borders


def pixel_values(segments: list[np.ndarray]) -> np.ndarray:
    """DetrImageProcessor.preprocess(do_resize=False): rescale by 1/255, normalise, channels first."""
    batch = (np.stack(segments).astype(np.float64) * (1 / 255)).astype(np.float32)
    batch = (batch - _MEAN) / _STD
    return np.ascontiguousarray(batch.transpose(0, 3, 1, 2))


def detections(logits: np.ndarray, boxes: np.ndarray,
               borders: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """post_process_object_detection(threshold 0) and the box centres in spectrogram frames:
    (positions, scores), sorted by position, then score."""
    logits = np.asarray(logits, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    scores = (exp / exp.sum(axis=-1, keepdims=True))[..., :-1].max(axis=-1)
    centre, width = boxes[..., 0], boxes[..., 2]
    left = (centre - np.float32(0.5) * width) * np.float32(WINDOW)
    right = (centre + np.float32(0.5) * width) * np.float32(WINDOW)
    frames = np.floor((left + right) / 2) + np.asarray(borders, dtype=np.float32)[:, None]
    positions, scores = frames.astype(np.int64).ravel(), scores.astype(np.float64).ravel()
    order = np.lexsort((scores, positions))
    return positions[order], scores[order]


def _local_maxima(values: np.ndarray) -> np.ndarray:
    """scipy.signal.find_peaks without conditions: never the ends, a plateau in its middle."""
    found = []
    i, last = 1, len(values) - 1
    while i < last:
        if values[i - 1] < values[i]:
            ahead = i + 1
            while ahead < last and values[ahead] == values[i]:
                ahead += 1
            if values[ahead] < values[i]:
                found.append((i + ahead - 1) // 2)
                i = ahead
        i += 1
    return np.array(found, dtype=np.int64)


def peaks(scores: np.ndarray, height: float = HEIGHT) -> np.ndarray:
    """Indices of the peaks of the min-max scaled scores that reach `height`."""
    scores = np.asarray(scores, dtype=np.float64)
    if len(scores) < 3 or scores.max() == scores.min():
        return np.array([], dtype=np.int64)
    scaled = (scores - scores.min()) / (scores.max() - scores.min())
    found = _local_maxima(scaled)
    return found[scaled[found] >= height] if len(found) else found


def _nearest_bar(time: float, downbeats: np.ndarray) -> int | None:
    after = int(np.searchsorted(downbeats, time))
    bar = min((j for j in (after - 1, after) if 0 <= j < len(downbeats)),
              key=lambda j: abs(downbeats[j] - time))
    neighbour = bar + 1 if bar + 1 < len(downbeats) else bar - 1
    if abs(downbeats[bar] - time) > SNAP_BARS * abs(downbeats[neighbour] - downbeats[bar]):
        return None
    return bar


def snap(frames: np.ndarray, scores: np.ndarray, downbeats: np.ndarray) -> list[dict]:
    """Peaks -> contract cues: on the nearest downbeat, one per MIN_GAP_BARS (the stronger stays),
    at most MAX_CUES (the strongest), sorted by time."""
    downbeats = np.asarray(downbeats, dtype=np.float64)
    if len(downbeats) < 2:
        return []
    candidates = []
    for frame, score in zip(frames, scores):
        bar = _nearest_bar(float(frame) * HOP / SAMPLE_RATE, downbeats)
        if bar is not None:
            candidates.append((float(score), bar))
    kept: list[tuple[float, int]] = []
    for score, bar in sorted(candidates, key=lambda c: (-c[0], c[1])):
        if all(abs(bar - other) >= MIN_GAP_BARS for _, other in kept):
            kept.append((score, bar))
    kept = sorted(kept[:MAX_CUES], key=lambda c: c[1])
    return [{"time": round(float(downbeats[bar]), 3), "bar": int(bar), "kind": "cue",
             "confidence": round(min(max(score, 0.0), 1.0), 3)} for score, bar in kept]


# -- the model and the spectrogram, in the image

def mel_db(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    """librosa.load(sr=22050) then melspectrogram(n_fft=2048) and power_to_db(ref=np.max)."""
    import librosa
    audio = np.asarray(mono, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE,
                                 res_type="soxr_hq")
    mel = librosa.feature.melspectrogram(y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP)
    return librosa.power_to_db(mel, ref=np.max)


def load_detr(device: str) -> ModelFn:
    """The fine-tuned DETR from the weights folder: (N, 3, 128, 355) -> (logits, pred_boxes)."""
    import torch
    from transformers import DetrForObjectDetection
    folder, _ = fetch_weights()
    # use_pretrained_backbone=False: the ResNet-50 weights are in model.safetensors; True would
    # make timm fetch ImageNet weights from the network first, only to overwrite them.
    model = DetrForObjectDetection.from_pretrained(str(folder), use_pretrained_backbone=False,
                                                   local_files_only=True)
    model.to(device).eval()

    def run(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            out = model(pixel_values=torch.from_numpy(values).to(device))
        return (out.logits.float().cpu().numpy(), out.pred_boxes.float().cpu().numpy())
    return run


class CueDetr:
    """Callable (mono, sample rate, beats, downbeats) -> contract cues; the model loads once."""

    def __init__(self, device: str = "cpu", load_model: Callable[[str], ModelFn] = load_detr,
                 mel: Callable[[np.ndarray, int], np.ndarray] = mel_db):
        self._device = device
        self._load_model = load_model
        self._mel = mel
        self._model: ModelFn | None = None

    def __call__(self, mono: np.ndarray, sample_rate: int, beats: np.ndarray,
                 downbeats: np.ndarray) -> list[dict]:
        segments, borders = windows(paint(self._mel(mono, sample_rate)))
        if not segments:
            return []
        if self._model is None:
            self._model = self._load_model(self._device)
        logits, boxes = [], []
        for start in range(0, len(segments), BATCH):
            found_logits, found_boxes = self._model(pixel_values(segments[start:start + BATCH]))
            logits.append(found_logits)
            boxes.append(found_boxes)
        positions, scores = detections(np.concatenate(logits), np.concatenate(boxes), borders)
        chosen = peaks(scores)
        return snap(positions[chosen], scores[chosen], downbeats)
