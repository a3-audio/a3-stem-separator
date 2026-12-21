# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The analyzer the service's worker calls: Beat This! on this machine's GPU (or CPU), the event
rules on the CPU, then CUE-DETR's hot-cue suggestions on the same device. torch is imported on the
first job, not before."""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from stemseparator.analysis import analyze as analysis
from stemseparator.analysis import beats
from stemseparator.analysis import cues
from stemseparator.local_separator import DEVICE_KINDS, Probe, probe_machine

NAME = analysis.ANALYZER["name"]
VERSION = analysis.ANALYZER["version"]
INPUTS = ("mix", "stems")


@dataclass(frozen=True)
class Analysis:
    result: dict  # the schema-1 JSON
    seconds: float  # wall time of the analysis
    device: str  # e.g. NVIDIA A10; "cpu" on the CPU


def describe() -> dict:
    """The entry of GET /v1/info `analyzers`."""
    return {"name": NAME, "version": VERSION, "beats": analysis.ANALYZER["beats"],
            "events": analysis.ANALYZER["events"], "cues": analysis.ANALYZER["cues"],
            "inputs": list(INPUTS),
            "weights_ready": beats.weights_ready() and cues.weights_ready(),
            "models": [{"name": beats.NAME, "licence": beats.LICENCE},
                       {"name": cues.NAME, "licence": cues.LICENCE}]}


class LocalAnalyzer:
    def __init__(self, device: str = "auto", probe: Callable[[], Probe] = probe_machine,
                 make_tracker: Callable[[str], Callable] = beats.BeatThisTracker,
                 make_cue_detector: Callable[[str], analysis.CueDetector] = cues.CueDetr):
        if device not in DEVICE_KINDS:
            raise ValueError(f"device must be one of {', '.join(DEVICE_KINDS)}, not {device!r}")
        self._requested = device
        self._probe = probe
        self._make_tracker = make_tracker
        self._make_cue_detector = make_cue_detector
        self._cue_detector = None
        self._tracker = None
        self._device_name = ""

    def _ensure_tracker(self) -> None:
        if self._tracker is not None:
            return
        found = self._probe()
        cuda = found.cuda and self._requested != "cpu"
        self._device_name = found.gpu_name if cuda else "cpu"
        self._tracker = self._make_tracker("cuda" if cuda else "cpu")
        self._cue_detector = self._make_cue_detector("cuda" if cuda else "cpu")

    def analyze(self, audio: np.ndarray, sample_rate: int, stem_names,
                on_stage: analysis.StageFn = lambda text, progress: None) -> Analysis:
        started = time.monotonic()
        self._ensure_tracker()
        result = analysis.analyze(audio, sample_rate, stem_names, self._tracker,
                                  cue_detector=self._cue_detector, on_stage=on_stage)
        return Analysis(result, time.monotonic() - started, self._device_name)

    def analyze_grid(self, audio: np.ndarray, sample_rate: int,
                     on_stage: analysis.StageFn = lambda text, progress: None) -> Analysis:
        """A prepare job's first half: grid and cues of the original (`complete` false)."""
        started = time.monotonic()
        self._ensure_tracker()
        result = analysis.analyze_grid(audio, sample_rate, self._tracker,
                                       cue_detector=self._cue_detector, on_stage=on_stage)
        return Analysis(result, time.monotonic() - started, self._device_name)

    def add_events(self, grid: dict, stems: np.ndarray, stem_names, sample_rate: int,
                   on_stage: analysis.StageFn = lambda text, progress: None) -> Analysis:
        """A prepare job's second half: the events from the separated stems, on the CPU."""
        started = time.monotonic()
        result = analysis.add_events(grid, stems, stem_names, sample_rate, on_stage=on_stage)
        return Analysis(result, time.monotonic() - started, self._device_name)
