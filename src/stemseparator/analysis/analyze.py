# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The analyze job's result: beats, tempo, events, cues and, from stems, the per-beat curves
(analysis/curves.py) as the JSON A3 Tunes reads (schema 1).

A prepare job (API 1.2) makes the same document in two halves: `analyze_grid` on the original,
then `add_events` on the separated stems.

Input: either the mix (1 or 2 channels) or the four stems as eight channels, each stem a stereo
pair in the order of `stem_names`. Events from the mix alone are scaled by MIX_CONFIDENCE: without
stems, bass and drums are guessed from bands of the whole mix.
"""
import logging
import math
from typing import Callable

import numpy as np

from stemseparator.analysis import cues as cue_model
from stemseparator.analysis import curves as curve_model
from stemseparator.analysis import events as rules
from stemseparator.analysis import features as fx
from stemseparator.analysis import track

SCHEMA = 1
ANALYZER = {"name": "a3-analyze", "version": "1", "beats": "beat-this", "events": "a3-features-1",
            "cues": cue_model.LABEL}
MIX_CONFIDENCE = 0.7
STEM_COUNT = 4
_TIME_DECIMALS = 3
_ON_DOWNBEAT = 0.01  # seconds: an event's start or end is the time of its bar line
log = logging.getLogger("stemseparator.analysis")

BeatTracker = Callable[[np.ndarray, int], tuple]
CueDetector = Callable[[np.ndarray, int, np.ndarray, np.ndarray], list]
StageFn = Callable[[str, float], None]


def no_cues(mono: np.ndarray, sample_rate: int, beats: np.ndarray,
            downbeats: np.ndarray) -> list:
    """No cue model: no cues."""
    return []


def _ignore(text: str, progress: float) -> None:
    return None


def _split(audio: np.ndarray, stem_names) -> tuple[np.ndarray, dict | None]:
    """(mono mix, stems by name or None)."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, None]
    channels = audio.shape[1]
    if stem_names is None:
        if channels not in (1, 2):
            raise ValueError(f"a mix has 1 or 2 channels, not {channels}")
        return audio.mean(axis=1), None
    if len(stem_names) != STEM_COUNT or channels != 2 * STEM_COUNT:
        raise ValueError(f"four stems as eight channels are expected, got {len(stem_names)} "
                         f"names and {channels} channels")
    stems = {name: audio[:, 2 * i:2 * i + 2].mean(axis=1) for i, name in enumerate(stem_names)}
    return sum(stems.values()), stems


def _times(values) -> list[float]:
    return [round(float(value), _TIME_DECIMALS) for value in values]


def _event_json(event: rules.Event, bar_edges: np.ndarray, scale: float) -> dict:
    return {"kind": event.kind,
            "start": round(float(bar_edges[event.start_bar]), _TIME_DECIMALS),
            "end": round(float(bar_edges[event.end_bar]), _TIME_DECIMALS),
            "start_bar": int(event.start_bar), "end_bar": int(event.end_bar),
            "confidence": round(event.confidence * scale, 3),
            "evidence": event.evidence}


def _events(mono_or_stems: dict | np.ndarray, sample_rate: int, beats: np.ndarray,
            downbeats: np.ndarray, duration: float, on_stage: StageFn) -> list[dict]:
    """Events from the stems (a dict by name) at full confidence, or from the mix (an array)."""
    if not len(downbeats):
        return []
    stems = mono_or_stems if isinstance(mono_or_stems, dict) else None
    on_stage("features", 0.5)
    roles = track.roles_from_stems(stems) if stems else track.roles_from_mix(mono_or_stems)
    kick = track.kick_in_bass(stems) if stems else True  # the mix holds its kick
    features = track.measure(roles, sample_rate, beats, downbeats, duration, kick)
    on_stage("events", 0.9)
    scale = 1.0 if stems else MIX_CONFIDENCE
    return [_event_json(event, features.bar_edges, scale)
            for event in rules.detect_events(features)]


def _document(bpm: float, steady: float, beats, downbeats, found_events: list,
              found_cues: list, warnings: list[str], complete: bool,
              found_curves: dict | None = None) -> dict:
    return {"schema": SCHEMA, "analyzer": dict(ANALYZER),
            "tempo": {"bpm": round(bpm, 2), "confidence": round(steady, 3)},
            "beats": _times(beats), "downbeats": _times(downbeats),
            "events": found_events, "cues": found_cues, "curves": found_curves,
            "complete": complete, "warnings": warnings}


def _curves(stems: dict | None, sample_rate: int, beats: np.ndarray,
            on_stage: StageFn) -> dict | None:
    """Curves need the stems: a mix analysis has none."""
    if stems is None:
        return None
    on_stage("curves", 0.92)
    return curve_model.beat_curves(stems, sample_rate, beats)


def _track_beats(beat_tracker: BeatTracker, mono: np.ndarray,
                 sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    beats, downbeats = (np.asarray(found, dtype=np.float64)
                        for found in beat_tracker(mono, sample_rate))
    return beats, downbeats


def analyze(audio: np.ndarray, sample_rate: int, stem_names, beat_tracker: BeatTracker,
            cue_detector: CueDetector = no_cues, on_stage: StageFn = _ignore) -> dict:
    mono, stems = _split(audio, stem_names)
    duration = len(mono) / sample_rate
    on_stage("beats", 0.1)
    beats, downbeats = _track_beats(beat_tracker, mono, sample_rate)
    bpm, steady = fx.tempo_from_beats(beats)
    found_events = _events(stems or mono, sample_rate, beats, downbeats, duration, on_stage)
    found_curves = _curves(stems, sample_rate, beats, on_stage)
    on_stage("cues", 0.95)
    found_cues, warnings = _cues(cue_detector, mono, sample_rate, beats, downbeats)
    return _document(bpm, steady, beats, downbeats, found_events, found_cues, warnings, True,
                     found_curves)


def analyze_grid(audio: np.ndarray, sample_rate: int, beat_tracker: BeatTracker,
                 cue_detector: CueDetector = no_cues, on_stage: StageFn = _ignore) -> dict:
    """The first half of a prepare job: grid, tempo and cues of the original, no events yet
    (`complete` false)."""
    mono, _ = _split(audio, None)
    on_stage("beats", 0.1)
    beats, downbeats = _track_beats(beat_tracker, mono, sample_rate)
    bpm, steady = fx.tempo_from_beats(beats)
    on_stage("cues", 0.5)
    found_cues, warnings = _cues(cue_detector, mono, sample_rate, beats, downbeats)
    return _document(bpm, steady, beats, downbeats, [], found_cues, warnings, False)


def add_events(grid: dict, stems: np.ndarray, stem_names, sample_rate: int,
               on_stage: StageFn = _ignore) -> dict:
    """The second half of a prepare job: the events and curves from the separated stems
    ((4, frames, 2), named in that order) on the grid's beats, events at full confidence.
    `grid` stays unchanged."""
    stems = np.asarray(stems)
    if stems.ndim != 3 or stems.shape[0] != STEM_COUNT or len(stem_names) != STEM_COUNT:
        raise ValueError(f"four stems as (4, frames, channels) are expected, got "
                         f"{stems.shape} and {len(stem_names)} names")
    by_name = {name: stems[i].astype(np.float64).mean(axis=1)
               for i, name in enumerate(stem_names)}
    beats = np.asarray(grid["beats"], dtype=np.float64)
    downbeats = np.asarray(grid["downbeats"], dtype=np.float64)
    duration = stems.shape[1] / sample_rate
    found_events = _events(by_name, sample_rate, beats, downbeats, duration, on_stage)
    found_curves = _curves(by_name, sample_rate, beats, on_stage)
    return {**grid, "events": found_events, "curves": found_curves, "complete": True}


def _cues(cue_detector: CueDetector, mono: np.ndarray, sample_rate: int, beats: np.ndarray,
          downbeats: np.ndarray) -> tuple[list, list[str]]:
    """(cues, warnings). The cues are suggestions: a model that fails or answers outside the
    contract costs them, never the beats and events."""
    try:
        found = list(cue_detector(mono, sample_rate, beats, downbeats))
        _check_cues(found)
        return found, []
    except Exception as error:
        # The text stays in the server log: it may name paths of the server.
        log.warning("cue model failed, the analysis goes on without cues", exc_info=True)
        return [], [f"cues: the cue model failed ({type(error).__name__})"]


# -- the contract, checked before a result leaves the server

def _fail(message: str):
    raise ValueError(f"analysis result: {message}")


def _number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _unit(value) -> bool:
    return _number(value) and 0.0 <= value <= 1.0


def _numbers(value) -> bool:
    if isinstance(value, list):
        return all(_numbers(item) for item in value)
    return _number(value)


def _check_event(event: dict, downbeats: list) -> None:
    if not isinstance(event, dict) or event.get("kind") not in rules.KINDS:
        _fail(f"unknown event {event!r}")
    start_bar, end_bar = event.get("start_bar"), event.get("end_bar")
    if not (_integer(start_bar) and _integer(end_bar)) or not 0 <= start_bar < end_bar:
        _fail("an event's bars must be integers with start_bar < end_bar")
    if not (_number(event.get("start")) and _number(event.get("end"))):
        _fail("an event's times must be numbers")
    if start_bar >= len(downbeats) or abs(event["start"] - downbeats[start_bar]) > _ON_DOWNBEAT:
        _fail("an event must start on its downbeat")
    if end_bar < len(downbeats) and abs(event["end"] - downbeats[end_bar]) > _ON_DOWNBEAT:
        _fail("an event must end on its downbeat")
    if not _unit(event.get("confidence")):
        _fail("an event's confidence must be in [0, 1]")
    evidence = event.get("evidence")
    if not isinstance(evidence, dict) or not all(_numbers(v) for v in evidence.values()):
        _fail("evidence must map names to numbers or lists of numbers")


def _check_order(found: list) -> None:
    starts = [event["start"] for event in found]
    if starts != sorted(starts):
        _fail("events must be sorted by start")
    for kind in rules.KINDS:
        spans = [(e["start_bar"], e["end_bar"]) for e in found if e["kind"] == kind]
        if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
            _fail(f"{kind} events overlap")


def _check_cue(cue) -> None:
    if (not isinstance(cue, dict) or cue.get("kind") != "cue" or not _number(cue.get("time"))
            or not _integer(cue.get("bar")) or not _unit(cue.get("confidence"))):
        _fail(f"a cue must be {{time, bar, kind: 'cue', confidence}}, not {cue!r}")


def _check_cues(found) -> None:
    if not isinstance(found, list):
        _fail("cues must be a list")
    for cue in found:
        _check_cue(cue)
    times = [cue["time"] for cue in found]
    if times != sorted(times):
        _fail("cues must be sorted by time")


def _check_curve(values, beat_count: int, check, what: str) -> None:
    if not isinstance(values, list) or len(values) != beat_count \
            or not all(check(value) for value in values):
        _fail(f"curves: {what} must be {beat_count} values")


def _check_stem_curves(stem, beat_count: int) -> None:
    if not isinstance(stem, dict) or not isinstance(stem.get("name"), str) \
            or stem.get("role") not in track.ROLES:
        _fail(f"curves: a stem needs a name and a role of {track.ROLES}")
    label = stem["name"]
    _check_curve(stem.get("level_db"), beat_count, _number, f"{label}.level_db")
    _check_curve(stem.get("onsets"), beat_count, lambda n: _integer(n) and n >= 0,
                 f"{label}.onsets (integers >= 0)")
    _check_curve(stem.get("centroid_hz"), beat_count, lambda n: _number(n) and n >= 0,
                 f"{label}.centroid_hz (>= 0)")
    _check_curve(stem.get("flatness"), beat_count, _unit, f"{label}.flatness (0..1)")
    if stem["role"] not in curve_model.PITCHED_ROLES:
        if stem.get("pitch_hz") is not None:
            _fail(f"curves: {label} has no pitch (null)")
        return
    _check_curve(stem.get("pitch_hz"), beat_count, lambda n: _number(n) and n >= 0,
                 f"{label}.pitch_hz (>= 0)")


def _check_curves(found, beats: list) -> None:
    if found is None:
        return
    if not isinstance(found, dict):
        _fail("curves must be an object or null")
    beat_count = found.get("beat_count")
    if not _integer(beat_count) or beat_count != len(beats):
        _fail("curves.beat_count must be the number of beats")
    stems = found.get("stems")
    if not isinstance(stems, list) or len(stems) != STEM_COUNT:
        _fail(f"curves.stems must list {STEM_COUNT} stems")
    for stem in stems:
        _check_stem_curves(stem, beat_count)


def validate_result(result: dict) -> None:
    """Raises ValueError where the result breaks the contract; `cues`, `curves` and `warnings`
    may be absent."""
    if result.get("schema") != SCHEMA:
        _fail(f"schema must be {SCHEMA}")
    if not isinstance(result.get("analyzer"), dict):
        _fail("analyzer missing")
    tempo = result.get("tempo")
    if not isinstance(tempo, dict) or not _number(tempo.get("bpm")) \
            or not _unit(tempo.get("confidence")):
        _fail("tempo must be {bpm, confidence in [0, 1]}")
    for name in ("beats", "downbeats"):
        if not isinstance(result.get(name), list) or not _numbers(result[name]):
            _fail(f"{name} must be a list of numbers")
    found = result.get("events")
    if not isinstance(found, list):
        _fail("events must be a list")
    for event in found:
        _check_event(event, result["downbeats"])
    _check_order(found)
    if "cues" in result:
        _check_cues(result["cues"])
    _check_curves(result.get("curves"), result["beats"])
    if not isinstance(result.get("complete", True), bool):
        _fail("complete must be a boolean")
    warnings = result.get("warnings", [])
    if not isinstance(warnings, list) or not all(isinstance(w, str) for w in warnings):
        _fail("warnings must be a list of strings")
