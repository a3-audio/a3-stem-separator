# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""One separation on this machine: the body shared by the Modal function and the HTTP service.

torch is imported only when a device is made, so this module imports where torch is absent
(tests, the maintainer's CLI); running a model still needs the image.
"""
import dataclasses
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from stemseparator import cost, sumcheck, transport
from stemseparator.remote import assemble, runner
from stemseparator.remote.registry import MODEL_SAMPLE_RATE, MODEL_SETS, MODELS, ModelSet, ModelSpec
from stemseparator.separator import Separation

# (stage text, progress 0..1) before each step; it may raise to stop the run there.
StageFn = Callable[[str, float], None]


@dataclass(frozen=True)
class Device:
    name: str  # "NVIDIA A10", or "cpu"
    run: Callable[[ModelSpec, np.ndarray], dict[str, np.ndarray]]


class WeightsDownloadFailed(Exception):
    transient = True

    def __init__(self, model: str):
        super().__init__(f"could not download the weights for {model}")
        self.model = model


def torch_device(kind: str = "cuda") -> Device:
    """kind: cuda, cpu, or auto (cuda when present)."""
    import torch
    if kind == "auto":
        kind = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(kind)
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return Device(name=name, run=lambda spec, mix: runner.run_model(spec, mix, device))


def model_set_named(name: str) -> ModelSet:
    if name not in MODEL_SETS:
        raise ValueError(f"unknown model set '{name}' (known: {', '.join(MODEL_SETS)})")
    return MODEL_SETS[name]


def model_stage(model_set: str, model: str) -> tuple[str, float]:
    """Stage text and progress just before `model` runs; progress counts checkpoint runs."""
    models = model_set_named(model_set).models
    index = models.index(model)
    runs_before = sum(len(MODELS[name].checkpoints) for name in models[:index])
    progress = round(runs_before / cost.checkpoint_runs(model_set), 2)
    return f"model {index + 1}/{len(models)} ({model})", progress


def _ignore(*args) -> None:
    return None


def _download(model_set: str, model: str, on_stage: StageFn,
              download: Callable[[ModelSpec], bool]) -> bool:
    text, _ = model_stage(model_set, model)
    on_stage(f"{text}: downloading weights", 0.0)
    try:
        return download(MODELS[model])
    except Exception as error:
        # Network, HTTP and hash failures all mean the same to the caller: no weights.
        raise WeightsDownloadFailed(model) from error


def separate_audio(audio: np.ndarray, sample_rate: int, model_set: str, device: Device,
                   on_stage: StageFn = _ignore, on_downloaded: Callable[[bool], None] = _ignore,
                   download: Callable[[ModelSpec], bool] = runner.download_missing) -> Separation:
    """audio: float32 (frames, channels) at any rate; stems come back at MODEL_SAMPLE_RATE."""
    started = time.monotonic()
    chosen = model_set_named(model_set)
    mix = runner.resample(audio.T, sample_rate, MODEL_SAMPLE_RATE)
    downloaded = [_download(model_set, name, on_stage, download) for name in chosen.models]
    on_downloaded(any(downloaded))

    def run(name: str, signal: np.ndarray) -> dict[str, np.ndarray]:
        on_stage(*model_stage(model_set, name))
        return device.run(MODELS[name], signal)

    separated = assemble.separate_with_set(chosen, mix, run)
    stems = np.ascontiguousarray(np.transpose(separated, (0, 2, 1)))
    del separated
    residual = sumcheck.residual_db(mix.T, stems)
    return Separation(stems, time.monotonic() - started, device.name, MODEL_SAMPLE_RATE, residual,
                      chosen.stem_names)


def separate_local(upload: bytes, model_set: str, device: Device, on_stage: StageFn = _ignore,
                   on_downloaded: Callable[[bool], None] = _ignore,
                   download: Callable[[ModelSpec], bool] = runner.download_missing) -> Separation:
    """The track file's bytes in; gpu_seconds includes decoding, as the Modal function did."""
    started = time.monotonic()
    model_set_named(model_set)
    audio, sample_rate = transport.decode_upload(upload)
    separation = separate_audio(audio, sample_rate, model_set, device, on_stage, on_downloaded,
                                download)
    return dataclasses.replace(separation, gpu_seconds=time.monotonic() - started)
