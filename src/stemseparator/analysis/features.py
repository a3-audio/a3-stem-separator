# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame features of one stem and their reduction to beats and bars. numpy only.

The frame size follows the sample rate (about 46 ms, hop a quarter of it), so the same code runs
on 44.1 kHz stems and on the tests' 22.05 kHz signals.
"""
from dataclasses import dataclass

import numpy as np

LOW_BAND = (20.0, 150.0)  # bass and kick fundamentals
ROLL_BAND = (200.0, 4000.0)  # snare body and crack; hats sit above it
SILENCE_DB = -120.0
FRAME_SECONDS = 0.046
_BLOCK_FRAMES = 2048
_EPS = 1e-20
# Onset picking: a peak must rise above its local median by a share of the distance to the
# local maximum (so a dense roll is not judged against an isolated hit after silence), and
# above a small share of the track's loudest flux (so noise in silence is not an onset).
_ONSET_SHARE = 0.3
_ONSET_FLOOR = 0.02
_MEDIAN_SECONDS = 0.5
_MAX_SECONDS = 1.0
MIN_ONSET_GAP = 0.035


@dataclass(frozen=True)
class FrameFeatures:
    times: np.ndarray  # frame centres in seconds
    low_power: np.ndarray  # mean power in LOW_BAND
    total_power: np.ndarray  # mean power over the whole spectrum
    centroid_hz: np.ndarray  # spectral centroid; 0 for a silent frame
    roll_flux: np.ndarray  # positive magnitude change in ROLL_BAND (onset strength);
    # linear, not log: a hit after silence would otherwise dwarf the hits inside a dense roll
    flux: np.ndarray  # positive magnitude change over the whole spectrum (any attack)
    flatness: np.ndarray  # geometric over arithmetic mean of the power spectrum, 0..1;
    # near 1 for noise, near 0 for a tone, 0 for a silent frame


def to_mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    return audio.mean(axis=1) if audio.ndim == 2 else audio


def _frame_size(sample_rate: int) -> int:
    return 1 << int(round(np.log2(FRAME_SECONDS * sample_rate)))


def _power_blocks(signal: np.ndarray, size: int, hop: int):
    """(first frame index, power spectra of up to _BLOCK_FRAMES frames), the signal zero-padded
    by half a frame on both sides so the first frame is centred at 0 s."""
    padded = np.pad(signal, (size // 2, size // 2))
    count = max(1, 1 + (len(padded) - size) // hop)
    window = np.hanning(size)
    all_frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    for first in range(0, count, _BLOCK_FRAMES):
        frames = all_frames[first:first + _BLOCK_FRAMES]
        yield first, np.abs(np.fft.rfft(frames * window, axis=1)) ** 2


def onset_lag(sample_rate: int) -> float:
    """The flux peaks about one hop before the hit: a frame's window reaches ahead of its centre."""
    return _frame_size(sample_rate) / 4 / sample_rate


def edge_margin(sample_rate: int) -> float:
    """Half a frame: how far a frame's window reaches beyond its centre."""
    return _frame_size(sample_rate) / 2 / sample_rate


def frame_features(signal: np.ndarray, sample_rate: int) -> FrameFeatures:
    signal = to_mono(signal)
    size = _frame_size(sample_rate)
    hop = size // 4
    freqs = np.fft.rfftfreq(size, 1 / sample_rate)
    low = (freqs >= LOW_BAND[0]) & (freqs <= LOW_BAND[1])
    roll = (freqs >= ROLL_BAND[0]) & (freqs <= ROLL_BAND[1])
    parts = {"low": [], "total": [], "centroid": [], "flux": [], "broad": [], "flat": []}
    previous = np.zeros((1, int(roll.sum())))  # silence before the track: a hit at 0 s counts
    previous_all = np.zeros((1, len(freqs)))
    for _, power in _power_blocks(signal, size, hop):
        total = power.sum(axis=1)
        parts["low"].append(power[:, low].mean(axis=1))
        parts["total"].append(power.mean(axis=1))
        centroid = power @ freqs / np.maximum(total, _EPS)
        parts["centroid"].append(np.where(total > _EPS, centroid, 0.0))
        roll_magnitude = np.sqrt(power[:, roll])
        rises = _rises(previous, roll_magnitude)
        parts["flux"].append(rises)
        previous = roll_magnitude[-1:]
        magnitude = np.sqrt(power)
        parts["broad"].append(_rises(previous_all, magnitude))
        previous_all = magnitude[-1:]
        parts["flat"].append(_flatness(power, total))
    count = sum(len(item) for item in parts["total"])
    return FrameFeatures(times=np.arange(count) * hop / sample_rate,
                         low_power=np.concatenate(parts["low"]),
                         total_power=np.concatenate(parts["total"]),
                         centroid_hz=np.concatenate(parts["centroid"]),
                         roll_flux=np.concatenate(parts["flux"]),
                         flux=np.concatenate(parts["broad"]),
                         flatness=np.concatenate(parts["flat"]))


def _rises(previous: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    return np.maximum(np.diff(np.vstack([previous, magnitude]), axis=0), 0.0).sum(axis=1)


def _flatness(power: np.ndarray, total: np.ndarray) -> np.ndarray:
    # The floor keeps one empty bin from pulling a frame to 0; it sits 200 dB under the mean.
    mean = total / power.shape[1]
    floor = np.maximum(mean, _EPS)[:, None] * 1e-20
    geometric = np.exp(np.mean(np.log(np.maximum(power, floor)), axis=1))
    flat = geometric / np.maximum(mean, _EPS)
    return np.where(total > _EPS, np.clip(flat, 0.0, 1.0), 0.0)


def _moving(reduce, values: np.ndarray, width: int) -> np.ndarray:
    half = min(width // 2, len(values) - 1)  # reflect needs fewer than len(values)
    padded = np.pad(values, (half, half), mode="reflect")
    return reduce(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)


def pick_onsets(envelope: np.ndarray, times: np.ndarray,
                min_gap: float = MIN_ONSET_GAP) -> np.ndarray:
    """Onset times: local maxima of the envelope that stand out from their surroundings (see
    _ONSET_SHARE and _ONSET_FLOOR), at least `min_gap` apart."""
    if len(envelope) < 3:
        return np.array([])
    loud = np.percentile(envelope, 99)
    if loud <= 0:
        return np.array([])
    frame = times[1] - times[0]
    baseline = _moving(np.median, envelope, max(3, int(_MEDIAN_SECONDS / frame)))
    local = _moving(np.max, envelope, max(3, int(_MAX_SECONDS / frame)))
    threshold = np.maximum(baseline + _ONSET_SHARE * (local - baseline), _ONSET_FLOOR * loud)
    # Zeros around the envelope, so the first and the last frame can be peaks too.
    around = np.concatenate([[0.0], envelope, [0.0]])
    is_peak = ((envelope >= around[:-2]) & (envelope > around[2:])
               & (envelope > threshold))
    onsets = []
    for index in np.flatnonzero(is_peak):
        if onsets and times[index] - onsets[-1] < min_gap:
            continue
        onsets.append(times[index])
    return np.array(onsets)


def interval_edges(points: np.ndarray, end: float) -> np.ndarray:
    """Beats or downbeats as interval starts, closed by one more edge: the median spacing after
    the last point, or the end of the track if that comes first."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.array([0.0, end])
    spacing = float(np.median(np.diff(points))) if len(points) > 1 else end - points[-1]
    return np.concatenate([points, [min(points[-1] + spacing, end)]])


def count_per_interval(event_times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(event_times, bins=edges)
    return counts


def _bins(times: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, times, side="right") - 1


def mean_per_interval(values: np.ndarray, times: np.ndarray, edges: np.ndarray,
                      margin: float = 0.0) -> np.ndarray:
    """Mean of the frames whose centre lies in each interval, `margin` seconds away from both of
    its edges where the interval is long enough (a frame near an edge hears the neighbour)."""
    count = len(edges) - 1
    index = _bins(times, edges)
    inside = (index >= 0) & (index < count)
    if margin > 0:
        start, end = edges[np.clip(index, 0, count - 1)], edges[np.clip(index, 0, count - 1) + 1]
        roomy = end - start > 4 * margin
        inside &= ~roomy | ((times >= start + margin) & (times <= end - margin))
    sums = np.bincount(index[inside], weights=values[inside], minlength=count)
    numbers = np.bincount(index[inside], minlength=count)
    return np.where(numbers > 0, sums / np.maximum(numbers, 1), 0.0)


def power_weighted_per_interval(values: np.ndarray, power: np.ndarray, times: np.ndarray,
                                edges: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Mean of a frame value weighted by the frame's power, so quiet frames (tails, gaps) do not
    decide the interval's brightness; 0 for a silent interval."""
    weighted = mean_per_interval(values * power, times, edges, margin)
    total = mean_per_interval(power, times, edges, margin)
    return np.where(total > 0, weighted / np.maximum(total, 1e-30), 0.0)


def to_db(power: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.maximum(10 * np.log10(np.maximum(power, 0.0)), SILENCE_DB)


def mean_db_per_interval(power: np.ndarray, times: np.ndarray, edges: np.ndarray,
                         margin: float = 0.0) -> np.ndarray:
    """Power is averaged before it becomes dB, so one loud hit counts as much as it sounds."""
    return to_db(mean_per_interval(power, times, edges, margin))


def tempo_from_beats(beats: np.ndarray) -> tuple[float, float]:
    """(BPM from the median beat interval, share of intervals within 5 % of that median)."""
    intervals = np.diff(np.asarray(beats, dtype=np.float64))
    if len(intervals) == 0:
        return 0.0, 0.0
    median = float(np.median(intervals))
    if median <= 0:
        return 0.0, 0.0
    steady = float(np.mean(np.abs(intervals - median) <= 0.05 * median))
    return 60.0 / median, steady
