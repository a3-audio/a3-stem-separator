# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Event rules on bar and beat features: drop, breakdown, build-up, roll. Our own code, no weights.

Levels are relative to the track: a stem's reference is the 90th percentile of its bar levels
(the loud, full sections). "Low" is more than LOW_BELOW_DB under the reference, "full" no more
than FULL_BELOW_DB under it. Bars count from 0 at the first downbeat; every event starts and ends
on a bar line.

Confidence, each term clipped to [0, 1]:
  drop       (0.5 * rise_db/12 + 0.25 * low_depth_db/20 + 0.25 * grid) * (away/4)^2 (>= 0.2)
             A drop bar has the bass at full for two bars and either low beats right before it
             (a cut-out: cut_beats) or a low bar within the 16 before it with no full bar since
             (the bass faded back in). rise_db: the drop bar's bass level over the beats before
             it (at least 8, or the whole cut-out), at least 3 dB; low_depth_db: full level
             minus the lowest bar of those 16; away: bars without full bass right before it (or
             the cut-out in bars): a one- or two-bar break stays under 0.5, a breakdown does not;
             grid: 1 on the phrase bars (every 8th, counted from the phase most drop candidates
             share, so a pickup bar before the first downbeat does not shift it), 0.5 on the
             other multiples of 4, else 0
  breakdown  0.6 * depth_db/20 + 0.4 * bars/8
             bass and drums both low for 4 bars (a one-bar gap does not split it); where the
             bass stem carries the kick (space4 `low`, or the mix), the bass alone decides.
             depth_db: mean of the smaller of bass and drums distance under their references
             (of the bass alone where it carries the kick)
  build-up   0.4 * rise_db/12 + 0.3 * octaves/1.5 + 0.3 * rising
             rise_db and octaves: level and brightness of the last two bars over the first two;
             rising: share of bar-to-bar steps that go up by more than 0.5 dB or 0.1 octave;
             of the windows of 4 to 16 bars before a drop, the most confident one wins
             (the longest among equals)
  roll       0.4 * log2(ratio)/3 + 0.3 * steps/3 + 0.3 * on_bar_line
             ratio: peak over first onset density; steps: how often the density rose;
             on_bar_line: 1 when the roll ends on a downbeat or one beat before it (the
             beat of silence before a drop)
"""
from dataclasses import dataclass, field

import numpy as np

from stemseparator.analysis.track import TrackFeatures

KINDS = ("build-up", "roll", "drop", "breakdown")
REFERENCE_PERCENTILE = 90
LOW_BELOW_DB = 10.0
FULL_BELOW_DB = 6.0
MIN_DROP_RISE_DB = 3.0
DROP_LOOKBACK_BEATS = 8
MAX_DROP_BARS = 16
LOW_LOOKBACK_BARS = 16
BREAK_BARS = 4  # a break this long or longer before the drop counts in full
MIN_BREAK_SHARE = 0.2
MIN_BREAKDOWN_BARS = 4
BUILD_UP_BARS = (4, 16)
MIN_BUILD_UP_RISE_DB = 3.0
MIN_BUILD_UP_OCTAVES = 0.5
RISING_STEP_DB = 0.5
RISING_STEP_OCTAVES = 0.1
ROLL_BEATS = (2, 8)
ROLL_MIN_PEAK = 4  # onsets per beat: sixteenths
ROLL_MAX_STEP = 2.5  # a step may double the density, not jump from quarters to sixteenths
ROLL_TOLERANCE = 0.75  # a beat may lose a quarter of its onsets and still count as a step up


@dataclass(frozen=True)
class Event:
    kind: str
    start_bar: int
    end_bar: int
    confidence: float
    evidence: dict = field(default_factory=dict)


def _clip(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _reference(levels: np.ndarray) -> float:
    return float(np.percentile(levels, REFERENCE_PERCENTILE)) if len(levels) else 0.0


def _power_mean_db(levels_db: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(10 ** (np.asarray(levels_db) / 10))))


def _grid_score(bar: int) -> float:
    if bar % 8 == 0:
        return 1.0
    return 0.5 if bar % 4 == 0 else 0.0


# -- drop

def _low_beats_before(beat: int, low: np.ndarray) -> int:
    count = 0
    while beat - count - 1 >= 0 and low[beat - count - 1]:
        count += 1
    return count


def _faded_in(bar: int, bass_bar: np.ndarray, low_level: float, full: np.ndarray) -> bool:
    """A low bar within LOW_LOOKBACK_BARS before `bar`, and no full bar since it."""
    for back in range(bar - 1, max(-1, bar - LOW_LOOKBACK_BARS - 1), -1):
        if full[back]:
            return False
        if bass_bar[back] < low_level:
            return True
    return False


def _drop_end(start: int, bass_bar: np.ndarray, low_level: float) -> int:
    end = start + 1
    while end < len(bass_bar) and end < start + MAX_DROP_BARS and bass_bar[end] >= low_level:
        end += 1
    return end


def _bars_below_full(bar: int, full: np.ndarray, cut_beats: int) -> float:
    """How long the bass was away: non-full bars right before `bar`, or the cut-out in bars."""
    count = 0
    while bar - count - 1 >= 0 and not full[bar - count - 1]:
        count += 1
    return max(float(count), cut_beats / 4)


def _phrase_phase(bars: list[int]) -> int:
    """The bar (mod 8) the phrases start on, from the drop candidates: a grid's first downbeat
    is often a pickup bar or two before the first phrase. 0 with fewer than three candidates."""
    if len(bars) < 3:
        return 0
    counts = np.bincount([bar % 8 for bar in bars], minlength=8)
    return int(np.argmax(counts))


def find_drops(f: TrackFeatures) -> list[Event]:
    reference = _reference(f.bass_db_bar)
    low_level, full_level = reference - LOW_BELOW_DB, reference - FULL_BELOW_DB
    low_beat = f.bass_db_beat < low_level
    full = f.bass_db_bar >= full_level
    first_beat_of_bar = {int(bar): beat for beat, bar in reversed(list(enumerate(f.beat_bar)))}
    candidates = []
    for bar in range(1, f.bars):
        sustained = full[bar] and (bar + 1 >= f.bars or full[bar + 1])
        beat = first_beat_of_bar.get(bar)
        if not sustained or beat is None:
            continue
        cut = _low_beats_before(beat, low_beat)
        if cut == 0 and not _faded_in(bar, f.bass_db_bar, low_level, full):
            continue
        before = f.bass_db_beat[max(0, beat - max(DROP_LOOKBACK_BEATS, cut)):beat]
        rise = float(f.bass_db_bar[bar] - _power_mean_db(before))
        if rise < MIN_DROP_RISE_DB:
            continue
        lookback = f.bass_db_bar[max(0, bar - LOW_LOOKBACK_BARS):bar]
        depth = float(full_level + FULL_BELOW_DB - np.min(lookback))
        candidates.append((bar, rise, cut, depth, _bars_below_full(bar, full, cut)))
    phase = _phrase_phase([bar for bar, *_ in candidates])
    drops: list[Event] = []
    for bar, rise, cut, depth, away in candidates:
        strength = (0.5 * _clip(rise / 12) + 0.25 * _clip(depth / 20)
                    + 0.25 * _grid_score(bar - phase))
        confidence = strength * max(_clip(away / BREAK_BARS) ** 2, MIN_BREAK_SHARE)
        if drops and drops[-1].end_bar > bar:
            drops[-1] = Event("drop", drops[-1].start_bar, bar, drops[-1].confidence,
                              drops[-1].evidence)
        drops.append(Event("drop", bar, _drop_end(bar, f.bass_db_bar, low_level),
                           _clip(confidence),
                           {"bass_energy_rise_db": round(rise, 1), "cut_beats": cut,
                            "bars_without_bass": round(away, 2), "phrase_phase": phase}))
    return drops


# -- breakdown

def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for index, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    return runs


def find_breakdowns(f: TrackFeatures) -> list[Event]:
    bass_ref, drums_ref = _reference(f.bass_db_bar), _reference(f.drums_db_bar)
    bass_under = bass_ref - f.bass_db_bar
    drums_under = drums_ref - f.drums_db_bar
    quiet = (bass_under > LOW_BELOW_DB) & ((drums_under > LOW_BELOW_DB) | f.kick_in_bass)
    gaps = np.flatnonzero(~quiet[1:-1] & quiet[:-2] & quiet[2:]) + 1
    quiet[gaps] = True
    found = []
    for start, end in _runs(quiet):
        bars = end - start
        if bars < MIN_BREAKDOWN_BARS:
            continue
        under = bass_under if f.kick_in_bass else np.minimum(bass_under, drums_under)
        depth = float(np.mean(under[start:end]))
        confidence = 0.6 * _clip(depth / 20) + 0.4 * _clip(bars / 8)
        found.append(Event("breakdown", start, end, _clip(confidence),
                           {"depth_db": round(depth, 1), "bars": bars}))
    return found


# -- build-up

def _octaves(centroids: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(centroids, 20.0))


def _build_up_candidate(f: TrackFeatures, start: int, end: int) -> tuple[float, dict] | None:
    level = f.riser_db_bar[start:end]
    bright = _octaves(f.centroid_hz_bar[start:end])
    rise = float(np.mean(level[-2:]) - np.mean(level[:2]))
    octaves = float(np.mean(bright[-2:]) - np.mean(bright[:2]))
    if rise < MIN_BUILD_UP_RISE_DB and octaves < MIN_BUILD_UP_OCTAVES:
        return None
    rising = float(np.mean((np.diff(level) > RISING_STEP_DB)
                           | (np.diff(bright) > RISING_STEP_OCTAVES)))
    confidence = _clip(0.4 * _clip(rise / 12) + 0.3 * _clip(octaves / 1.5) + 0.3 * rising)
    return confidence, {"confidence": confidence,
                   "evidence": {"level_rise_db": round(rise, 1),
                                "centroid_rise_octaves": round(octaves, 2),
                                "rising_share": round(rising, 2)}}


def find_build_ups(f: TrackFeatures, drop_bars: list[int]) -> list[Event]:
    """For each drop, the 4 to 16 bars before it whose level rises most steadily."""
    found: list[Event] = []
    earliest = 0
    for drop in sorted(drop_bars):
        best = None
        for bars in range(BUILD_UP_BARS[0], BUILD_UP_BARS[1] + 1):
            start = drop - bars
            if start < earliest:
                break
            candidate = _build_up_candidate(f, start, drop)
            # >=: of equally confident windows the longest, where the rise begins
            if candidate and (best is None or candidate[0] >= best[0][0]):
                best = (candidate, start)
        if best is not None:
            (_, detail), start = best
            found.append(Event("build-up", start, drop, detail["confidence"], detail["evidence"]))
        earliest = drop
    return found


# -- roll

def _is_roll_window(window: np.ndarray) -> bool:
    if window[0] < 1 or window[-1] < ROLL_MIN_PEAK or window[-1] < 2 * window[0]:
        return False
    for before, after in zip(window[:-1], window[1:]):
        if after < ROLL_TOLERANCE * before or after > ROLL_MAX_STEP * before:
            return False
    return True


def _roll_beats(density: np.ndarray) -> np.ndarray:
    marked = np.zeros(len(density), dtype=bool)
    for start in range(len(density)):
        for length in range(ROLL_BEATS[0], ROLL_BEATS[1] + 1):
            window = density[start:start + length]
            if len(window) == length and _is_roll_window(window):
                marked[start:start + length] = True
    return marked


def _roll_event(f: TrackFeatures, density: np.ndarray, start: int, end: int) -> Event | None:
    # The roll begins where the snare first plays faster than quarters.
    faster = np.flatnonzero(density[start:end] >= 2)
    if len(faster) == 0:
        return None
    start += int(faster[0])
    span = density[start:end]
    ratio = float(span.max() / max(span[0], 1))
    steps = int(np.sum(np.diff(np.maximum.accumulate(span)) > 0))
    beat_bar = f.beat_bar
    end_time = f.beat_edges[end]
    beat = float(np.median(np.diff(f.beat_edges))) if len(f.beat_edges) > 1 else 0.0
    to_next_bar = f.bar_edges[f.bar_edges >= end_time - 0.05] - end_time
    on_bar_line = float(len(to_next_bar) > 0 and to_next_bar[0] <= beat + 0.05)
    confidence = 0.4 * _clip(np.log2(ratio) / 3) + 0.3 * _clip(steps / 3) + 0.3 * on_bar_line
    return Event("roll", int(beat_bar[start]), int(beat_bar[end - 1]) + 1, _clip(confidence),
                 {"onset_density_per_beat": [int(value) for value in span[:32]],
                  "roll_start_s": round(float(f.beat_edges[start]), 3),
                  "roll_end_s": round(float(end_time), 3)})


def find_rolls(f: TrackFeatures) -> list[Event]:
    density = np.asarray(f.roll_onsets_beat)
    found: list[Event] = []
    for start, end in _runs(_roll_beats(density)):
        event = _roll_event(f, density, start, end)
        if event is None:
            continue
        if found and found[-1].end_bar > event.start_bar:
            previous = found.pop()
            event = Event("roll", previous.start_bar, max(previous.end_bar, event.end_bar),
                          max(previous.confidence, event.confidence), event.evidence)
        found.append(event)
    return found


# -- all

def _vocal_presence(f: TrackFeatures, event: Event) -> float:
    present = f.vocals_db_bar[event.start_bar:event.end_bar] > _reference(f.vocals_db_bar) - 15
    return round(float(np.mean(present)), 2) if len(present) else 0.0


def detect_events(f: TrackFeatures) -> list[Event]:
    drops = find_drops(f)
    found = (find_build_ups(f, [drop.start_bar for drop in drops]) + find_rolls(f) + drops
             + find_breakdowns(f))
    found = [Event(e.kind, e.start_bar, e.end_bar, e.confidence,
                   {**e.evidence, "vocals_presence": _vocal_presence(f, e)}) for e in found]
    return sorted(found, key=lambda e: (e.start_bar, KINDS.index(e.kind)))
