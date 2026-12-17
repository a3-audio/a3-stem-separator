# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""From four stems (or the mix) and a beat grid to the per-beat and per-bar numbers the event
rules read. numpy only.

Roles, whatever the model set calls its stems:
  bass   - `low` (bass + kick) or `bass`: low-band energy, cut-outs and returns
  drums  - `tops` (drums without kick) or `drums`: level, and onsets in the snare band (rolls)
  music  - `music` or `other`: summed with drums for the riser level and brightness
  vocals - `vocals`: presence, as evidence only
"""
from dataclasses import dataclass

import numpy as np

from stemseparator.analysis import features as fx

ROLE_OF_STEM = {"low": "bass", "bass": "bass", "tops": "drums", "drums": "drums",
                "music": "music", "other": "music", "vocals": "vocals"}
ROLES = ("bass", "drums", "music", "vocals")


@dataclass(frozen=True)
class TrackFeatures:
    bar_edges: np.ndarray  # n_bars + 1 times; bar 0 starts at the first downbeat
    beat_edges: np.ndarray  # n_beats + 1 times, beats from the first downbeat on
    bass_db_beat: np.ndarray
    bass_db_bar: np.ndarray
    drums_db_bar: np.ndarray
    riser_db_bar: np.ndarray  # drums + music level
    centroid_hz_bar: np.ndarray  # drums + music brightness, power-weighted
    vocals_db_bar: np.ndarray
    roll_onsets_beat: np.ndarray  # onsets per beat in the snare band of the drums
    kick_in_bass: bool = False  # the bass stem carries the kick (space4 `low`, or the mix)

    @property
    def bars(self) -> int:
        return len(self.bar_edges) - 1

    @property
    def beat_bar(self) -> np.ndarray:
        """The bar each beat starts in."""
        return np.searchsorted(self.bar_edges, self.beat_edges[:-1] + 1e-6, side="right") - 1


def roles_from_stems(stems: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    roles: dict[str, np.ndarray] = {}
    for name, audio in stems.items():
        if name not in ROLE_OF_STEM:
            raise ValueError(f"unknown stem name {name!r}")
        roles[ROLE_OF_STEM[name]] = fx.to_mono(audio)
    missing = [role for role in ROLES if role not in roles]
    if missing:
        raise ValueError(f"no stem for {', '.join(missing)}")
    return roles


def kick_in_bass(stem_names) -> bool:
    """space4 puts bass and kick together in `low`: there, the kick going is the bass going."""
    return "low" in stem_names


def roles_from_mix(mix: np.ndarray) -> dict[str, np.ndarray | None]:
    """The mix stands in for bass, drums and music; there is no vocal stem."""
    mono = fx.to_mono(mix)
    return {"bass": mono, "drums": mono, "music": np.zeros_like(mono), "vocals": None}


def _bar_centroid(frames: fx.FrameFeatures, edges: np.ndarray) -> np.ndarray:
    weighted = fx.mean_per_interval(frames.centroid_hz * frames.total_power, frames.times, edges)
    power = fx.mean_per_interval(frames.total_power, frames.times, edges)
    return np.where(power > 0, weighted / np.maximum(power, 1e-30), 0.0)


def measure(roles: dict[str, np.ndarray | None], sample_rate: int, beats: np.ndarray,
            downbeats: np.ndarray, duration: float, kick_in_bass: bool = False) -> TrackFeatures:
    downbeats = np.asarray(downbeats, dtype=np.float64)
    beats = np.asarray(beats, dtype=np.float64)
    downbeats, beats = downbeats[downbeats < duration], beats[beats < duration]
    if len(downbeats):
        beats = beats[beats >= downbeats[0] - 0.02]
    bar_edges = fx.interval_edges(downbeats, duration)
    beat_edges = fx.interval_edges(beats, duration)
    bass = fx.frame_features(roles["bass"], sample_rate)
    drums = fx.frame_features(roles["drums"], sample_rate)
    riser = fx.frame_features(roles["drums"] + roles["music"], sample_rate)
    onsets = fx.pick_onsets(drums.roll_flux, drums.times) + fx.onset_lag(sample_rate)
    margin = fx.edge_margin(sample_rate)
    if roles.get("vocals") is not None:
        vocals = fx.frame_features(roles["vocals"], sample_rate)
        vocals_db_bar = fx.mean_db_per_interval(vocals.total_power, vocals.times, bar_edges, margin)
    else:
        vocals_db_bar = np.full(len(bar_edges) - 1, fx.SILENCE_DB)
    return TrackFeatures(
        bar_edges=bar_edges, beat_edges=beat_edges,
        bass_db_beat=fx.mean_db_per_interval(bass.low_power, bass.times, beat_edges, margin),
        bass_db_bar=fx.mean_db_per_interval(bass.low_power, bass.times, bar_edges, margin),
        drums_db_bar=fx.mean_db_per_interval(drums.total_power, drums.times, bar_edges, margin),
        riser_db_bar=fx.mean_db_per_interval(riser.total_power, riser.times, bar_edges, margin),
        centroid_hz_bar=_bar_centroid(riser, bar_edges),
        vocals_db_bar=vocals_db_bar,
        roll_onsets_beat=fx.count_per_interval(onsets, beat_edges),
        kick_in_bass=kick_in_bass)
