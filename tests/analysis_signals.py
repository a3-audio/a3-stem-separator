# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""A generated dance track in four stems with known sections, for the analyze tests.

120 BPM, 4/4, one bar = 2 s. Bars (0-based, from the first downbeat at 0 s):
  0-7   full: kick + bass, snare on 2 and 4, eighth hats, pad, vocal
  8-15  breakdown: pad and vocal only
  16-23 build-up: pad, a noise riser that rises in level and brightness, a snare roll
        that goes 1/4 (bars 16-17), 1/8 (18-19), 1/16 (20-21), 1/32 (22-23); no bass;
        the last beat of bar 23 is silent
  24-31 drop: full again
  32-35 outro: drums (snare and hats) and pad, no bass
Stems are mono float64 at SAMPLE_RATE in space4 order: low, tops, music, vocals.
"""
import numpy as np

SAMPLE_RATE = 22050
BPM = 120.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT
BARS = 36
FULL = (range(0, 8), range(24, 32))
BREAKDOWN = range(8, 16)
BUILD_UP = range(16, 24)
OUTRO = range(32, 36)
DROP_BAR = 24


def _seconds(bars: float) -> int:
    return int(round(bars * BAR * SAMPLE_RATE))


def _decay(length: float, tau: float) -> np.ndarray:
    t = np.arange(int(length * SAMPLE_RATE)) / SAMPLE_RATE
    return np.exp(-t / tau)


def _add(target: np.ndarray, start_s: float, sound: np.ndarray) -> None:
    start = int(round(start_s * SAMPLE_RATE))
    end = min(len(target), start + len(sound))
    if start < end:
        target[start:end] += sound[:end - start]


def _kick() -> np.ndarray:
    envelope = _decay(0.25, 0.08)
    t = np.arange(len(envelope)) / SAMPLE_RATE
    return 0.9 * envelope * np.sin(2 * np.pi * (50 + 60 * np.exp(-t / 0.02)) * t)


def _bass_note() -> np.ndarray:
    t = np.arange(int(BEAT * SAMPLE_RATE)) / SAMPLE_RATE
    return 0.5 * np.sin(2 * np.pi * 55.0 * t) * np.minimum(1.0, (BEAT - t) / 0.02)


def _band_noise(rng, length: int, low: float, high: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(length))
    freqs = np.fft.rfftfreq(length, 1 / SAMPLE_RATE)
    spectrum[(freqs < low) | (freqs > high)] = 0
    noise = np.fft.irfft(spectrum, length)
    return noise / (np.max(np.abs(noise)) + 1e-12)


def _snare(rng) -> np.ndarray:
    envelope = _decay(0.12, 0.03)
    t = np.arange(len(envelope)) / SAMPLE_RATE
    body = np.sin(2 * np.pi * 190 * t)
    return 0.6 * envelope * (0.5 * body + _band_noise(rng, len(envelope), 300, 3500))


def _hat(rng) -> np.ndarray:
    envelope = _decay(0.05, 0.012)
    return 0.25 * envelope * _band_noise(rng, len(envelope), 7000, 10000)


def _pad(length: int) -> np.ndarray:
    t = np.arange(length) / SAMPLE_RATE
    return 0.08 * sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6))


def _vocal(length: int) -> np.ndarray:
    t = np.arange(length) / SAMPLE_RATE
    return 0.15 * np.sin(2 * np.pi * 440 * t + 3 * np.sin(2 * np.pi * 5 * t))


def _riser(rng) -> np.ndarray:
    """8 bars of noise that sweeps from 500 Hz to 8 kHz and rises 30 dB."""
    length = _seconds(8)
    out = np.zeros(length)
    block = int(0.05 * SAMPLE_RATE)
    for start in range(0, length, block):
        share = start / length
        size = min(block, length - start)
        centre = 500 * (16 ** share)
        piece = _band_noise(rng, size + 64, centre / 1.5, centre * 1.5)
        out[start:start + size] = piece[:size] * 10 ** ((-30 + 30 * share) / 20)
    return 0.8 * out


def _roll_division(bar: int) -> int:
    return {16: 1, 17: 1, 18: 2, 19: 2, 20: 4, 21: 4, 22: 8, 23: 8}[bar]


def make_stems(seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    length = _seconds(BARS)
    low, tops, music, vocals = (np.zeros(length) for _ in range(4))
    music += _pad(length)
    kick, bass, snare, hat = _kick(), _bass_note(), _snare(rng), _hat(rng)
    full_bars = [bar for section in FULL for bar in section]
    for bar in full_bars + list(OUTRO):
        for beat in range(4):
            start = (bar * 4 + beat) * BEAT
            if bar not in OUTRO:
                _add(low, start, kick)
                _add(low, start, bass)
            if beat in (1, 3):
                _add(tops, start, snare)
    for bar in full_bars + list(OUTRO):
        for eighth in range(8):
            _add(tops, bar * BAR + eighth * BEAT / 2, hat)
    for bar in list(range(0, 16)) + list(range(24, 32)):
        _add(vocals, bar * BAR, _vocal(_seconds(1)))
    _add(music, BUILD_UP.start * BAR, _riser(rng))
    for bar in BUILD_UP:
        division = _roll_division(bar)
        for hit in range(4 * division):
            if bar == 23 and hit >= 3 * division:
                break  # the silent last beat before the drop
            _add(tops, bar * BAR + hit * BEAT / division, snare * (0.5 + 0.5 * (bar - 16) / 8))
    gap = slice(int(round((23 * BAR + 3 * BEAT) * SAMPLE_RATE)), _seconds(24))
    for stem in (low, tops, music, vocals):
        stem[gap] = 0.0
    return {"low": low, "tops": tops, "music": music, "vocals": vocals}


def beat_grid() -> tuple[np.ndarray, np.ndarray]:
    beats = np.arange(BARS * 4) * BEAT
    return beats, beats[::4]
