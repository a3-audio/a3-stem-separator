# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Beats and downbeats from Beat This! (CPJKU, ISMIR 2024), inside the image only.

beat-this 1.1.0 and its checkpoint `final0` are MIT-licensed (code and published weights). The
checkpoint is fetched into the weights folder with a pinned sha256, as the separation models are;
torch and beat_this are imported on first use, so this module loads without them. No DBN
post-processing: that would need madmom, whose model files are non-commercial.
"""
from pathlib import Path

import numpy as np

from stemseparator.remote import runner
from stemseparator.remote.registry import Checkpoint

NAME = "beat-this-final0"
LICENCE = "MIT (beat-this 1.1.0 code and the published final0 weights, CPJKU)"
CHECKPOINT = Checkpoint(
    url="https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt",
    sha256="8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331")


def checkpoint_path() -> Path:
    return runner.weights_dir() / CHECKPOINT.url.rsplit("/", 1)[-1]


def weights_ready() -> bool:
    return checkpoint_path().is_file()


def fetch_checkpoint() -> tuple[Path, bool]:
    """(local path, True when it had to be downloaded)."""
    downloaded = runner.download_missing_files([(CHECKPOINT.url, CHECKPOINT.sha256)])
    return checkpoint_path(), downloaded


class BeatThisTracker:
    """Callable (mono or (frames, channels) audio, sample rate) -> (beats, downbeats) in seconds."""

    def __init__(self, device: str = "cpu"):
        self._device = device
        self._model = None
        self.downloaded = False

    def _load(self):
        from beat_this.inference import Audio2Beats
        path, self.downloaded = fetch_checkpoint()
        self._model = Audio2Beats(checkpoint_path=str(path), device=self._device, dbn=False)

    def __call__(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        if self._model is None:
            self._load()
        audio = np.asarray(audio, dtype=np.float64)
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        found_beats, found_downbeats = self._model(mono, sample_rate)
        return (np.asarray(found_beats, dtype=np.float64),
                np.asarray(found_downbeats, dtype=np.float64))
