# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-beat curves of the four stems: what the music does, one sample per beat of the grid.
Signal processing, numpy only, no model.

Per stem, per beat (the interval from a beat to the next; the last closed by the median beat
spacing):
  level_db     mean power in dB (features.to_db: -120 for silence), frames near the beat
               edges left out as in the event features
  onsets       attacks in the beat: onset picking (features.pick_onsets) on the stem's
               full-band spectral flux, counted from ONSET_EARLY before the beat (the tracker's
               beat may sit a few ms after the attack). Two attacks closer than
               features.MIN_ONSET_GAP (35 ms) count once, so the count saturates at about 28
               per second: 16 per beat is reachable up to about 107 BPM
  centroid_hz  spectral centroid weighted by frame power (brightness); 0 for silence
  flatness     spectral flatness weighted by frame power, 0..1 (noise near 0.5-1, a tone near 0)
  pitch_hz     music and vocals only: the median of the voiced frames' pitch, when at least
               half the beat's frames are voiced; else 0 (see `pitch_track` for the method)
No mix-level impact curve yet: full-band flux scores a pad's entry as high as a broadband hit,
and telling them apart is the effects step's design, not this one's.
"""
import numpy as np

from stemseparator.analysis import features as fx
from stemseparator.analysis.track import ROLE_OF_STEM

PITCHED_ROLES = ("music", "vocals")
ONSET_EARLY = 0.025  # seconds; under MIN_ONSET_GAP, so an attack is never counted twice
DECIMALS = 2
# Pitch (YIN, de Cheveigné and Kawahara 2002) on the stem brought down to about PITCH_RATE.
PITCH_RATE = 11025.0
PITCH_RANGE_HZ = (50.0, 1000.0)  # bass notes of a lead line up to a high soprano
YIN_THRESHOLD = 0.15  # cumulative mean normalised difference; lower = more periodic
VOICED_SHARE = 0.5
PITCH_FLOOR_DB = -70.0  # frames quieter than this (RMS in dBFS) are unvoiced
_PITCH_BLOCK = 1024


def _edges(beats: np.ndarray, duration: float) -> np.ndarray:
    """One interval per beat; beats past the end of the audio keep a short interval of their
    own, so the count stays that of the grid."""
    return fx.interval_edges(beats, max(duration, beats[-1] + 1e-3))


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(value), DECIMALS) for value in values]


# -- pitch

def _decimate(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
    """(signal, rate) at about PITCH_RATE: two moving averages of the factor (a triangular
    low-pass, its first zero at the new rate) and every factor-th sample. Enough for pitch: what
    still aliases is high and weak, and only adds to a frame's aperiodicity."""
    factor = max(1, int(round(sample_rate / PITCH_RATE)))
    if factor == 1:
        return signal, float(sample_rate)
    kernel = np.ones(factor) / factor
    smooth = np.convolve(np.convolve(signal, kernel, mode="same"), kernel, mode="same")
    return smooth[::factor], sample_rate / factor


def _cmnd(frames: np.ndarray, window: int, max_lag: int) -> np.ndarray:
    """YIN's cumulative mean normalised difference d'(tau), tau = 0..max_lag, per frame.
    d(tau) = e(0) + e(tau) - 2 r(tau), r by FFT, e from a running sum of squares."""
    size = 1 << int(np.ceil(np.log2(window + max_lag + 1)))
    head = np.fft.rfft(frames[:, :window], size, axis=1)
    whole = np.fft.rfft(frames, size, axis=1)
    r = np.fft.irfft(np.conj(head) * whole, size, axis=1)[:, :max_lag + 1]
    squares = np.concatenate([np.zeros((len(frames), 1)), np.cumsum(frames ** 2, axis=1)], axis=1)
    lags = np.arange(max_lag + 1)
    energy = squares[:, lags + window] - squares[:, lags]
    difference = np.maximum(energy[:, :1] + energy - 2 * r, 0.0)
    running = np.cumsum(difference[:, 1:], axis=1) / lags[1:]
    out = np.ones_like(difference)
    out[:, 1:] = difference[:, 1:] / np.maximum(running, 1e-30)
    return out


def _first_dips(cmnd: np.ndarray, min_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """(lag of the first local minimum under YIN_THRESHOLD at or after min_lag, found) per frame.
    The first dip, not the deepest: the deepest is often an octave below (twice the lag)."""
    middle = cmnd[:, 1:-1]
    dip = ((middle <= cmnd[:, :-2]) & (middle <= cmnd[:, 2:]) & (middle < YIN_THRESHOLD))
    dip[:, :max(0, min_lag - 1)] = False
    found = dip.any(axis=1)
    return np.argmax(dip, axis=1) + 1, found


def _refine(cmnd: np.ndarray, lag: np.ndarray) -> np.ndarray:
    """Parabolic interpolation around each lag (sub-sample period)."""
    rows = np.arange(len(lag))
    left, centre, right = cmnd[rows, lag - 1], cmnd[rows, lag], cmnd[rows, lag + 1]
    curvature = left - 2 * centre + right
    shift = np.where(curvature > 0, 0.5 * (left - right) / np.maximum(curvature, 1e-30), 0.0)
    return lag + np.clip(shift, -0.5, 0.5)


def pitch_track(signal: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """(frame centre times in s, pitch in Hz, 0 where unvoiced), one frame every ~23 ms.

    YIN on the mono stem brought down to ~11 kHz, window ~46 ms, range PITCH_RANGE_HZ. A frame
    is voiced when d' dips under YIN_THRESHOLD inside the range and its RMS is above
    PITCH_FLOOR_DB. Failure modes: on chords and dense mixes (the music stem) it reports the
    strongest common period, often the bass note or the root, sometimes nothing; octave errors
    are rare on clean tones but happen on breathy or distorted voices; noise, drums and
    glides faster than about a semitone per frame read as unvoiced; reverb tails keep the last
    note voiced for a while; anything under 50 Hz or over 1 kHz reads as unvoiced (or as a
    sub-harmonic inside the range).
    """
    mono, rate = _decimate(fx.to_mono(signal), sample_rate)
    window = 1 << int(round(np.log2(fx.FRAME_SECONDS * rate)))
    hop = window // 2
    max_lag = int(np.ceil(rate / PITCH_RANGE_HZ[0]))
    min_lag = int(np.floor(rate / PITCH_RANGE_HZ[1]))
    span = window + max_lag + 1
    padded = np.pad(mono, (window // 2, span))
    count = max(0, 1 + (len(mono) - 1) // hop)
    frames = np.lib.stride_tricks.sliding_window_view(padded, span)[::hop][:count]
    pitch = np.zeros(count)
    floor = 10 ** (PITCH_FLOOR_DB / 20)
    for first in range(0, count, _PITCH_BLOCK):
        block = frames[first:first + _PITCH_BLOCK]
        cmnd = _cmnd(block, window, max_lag)
        lag, found = _first_dips(cmnd, min_lag)
        loud = np.sqrt(np.mean(block[:, :window] ** 2, axis=1)) > floor
        period = _refine(cmnd, np.clip(lag, 1, max_lag - 1))
        pitch[first:first + len(block)] = np.where(found & loud, rate / period, 0.0)
    return np.arange(count) * hop / rate, pitch


def pitch_per_beat(times: np.ndarray, pitch: np.ndarray, edges: np.ndarray) -> np.ndarray:
    beat_count = len(edges) - 1
    index = np.searchsorted(edges, times, side="right") - 1
    out = np.zeros(beat_count)
    for beat in range(beat_count):
        inside = pitch[index == beat]
        voiced = inside[inside > 0]
        if len(inside) and len(voiced) >= VOICED_SHARE * len(inside):
            out[beat] = float(np.median(voiced))
    return out


# -- the curves

def _stem_curves(name: str, audio: np.ndarray, sample_rate: int, edges: np.ndarray) -> dict:
    role = ROLE_OF_STEM[name]
    frames = fx.frame_features(audio, sample_rate)
    margin = fx.edge_margin(sample_rate)
    onsets = fx.pick_onsets(frames.flux, frames.times) + fx.onset_lag(sample_rate)
    pitch = None
    if role in PITCHED_ROLES:
        pitch = _rounded(pitch_per_beat(*pitch_track(audio, sample_rate), edges))
    return {
        "name": name, "role": role,
        "level_db": _rounded(fx.mean_db_per_interval(frames.total_power, frames.times, edges,
                                                     margin)),
        "onsets": [int(n) for n in fx.count_per_interval(onsets, edges - ONSET_EARLY)],
        "centroid_hz": _rounded(fx.power_weighted_per_interval(
            frames.centroid_hz, frames.total_power, frames.times, edges, margin)),
        "flatness": _rounded(fx.power_weighted_per_interval(
            frames.flatness, frames.total_power, frames.times, edges, margin)),
        "pitch_hz": pitch,
    }


def _empty(stems: dict[str, np.ndarray]) -> dict:
    return {"beat_count": 0,
            "stems": [{"name": name, "role": ROLE_OF_STEM[name], "level_db": [], "onsets": [],
                       "centroid_hz": [], "flatness": [],
                       "pitch_hz": [] if ROLE_OF_STEM[name] in PITCHED_ROLES else None}
                      for name in stems]}


def beat_curves(stems: dict[str, np.ndarray], sample_rate: int, beats) -> dict:
    """The `curves` object of the analysis: the stems (mono, by name, in their order) on the
    grid's beats, every array beat_count long."""
    beats = np.asarray(beats, dtype=np.float64)
    if not len(beats):
        return _empty(stems)
    duration = max(len(audio) for audio in stems.values()) / sample_rate
    edges = _edges(beats, duration)
    return {"beat_count": int(len(beats)),
            "stems": [_stem_curves(name, audio, sample_rate, edges)
                      for name, audio in stems.items()]}
