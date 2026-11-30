# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Separation on this machine's GPU (or CPU), inside the service image."""
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from stemseparator.remote import runner
from stemseparator.remote.registry import MSST_DIR, ModelSpec
from stemseparator.remote.separate_local import Device, StageFn, separate_audio, torch_device
from stemseparator.separator import Separation, SeparatorUnavailable

DEVICE_KINDS = ("auto", "cuda", "cpu")


@dataclass(frozen=True)
class Probe:
    torch: bool
    msst: bool
    cuda: bool
    gpu_name: str
    gpu_memory_gb: float | None


@dataclass(frozen=True)
class DeviceInfo:
    kind: str  # cuda or cpu
    name: str
    memory_gb: float | None


def probe_machine() -> Probe:
    has_torch = importlib.util.find_spec("torch") is not None
    has_msst = (Path(MSST_DIR) / "utils" / "model_utils.py").is_file()
    if not has_torch:
        return Probe(False, has_msst, False, "", None)
    import torch
    if not torch.cuda.is_available():
        return Probe(True, has_msst, False, "", None)
    properties = torch.cuda.get_device_properties(0)
    return Probe(True, has_msst, True, properties.name, round(properties.total_memory / 1e9))


def _ignore(*args) -> None:
    return None


class LocalSeparator:
    def __init__(self, device: str = "auto", probe: Callable[[], Probe] = probe_machine,
                 make_device: Callable[[str], Device] = torch_device,
                 download: Callable[[ModelSpec], bool] = runner.download_missing):
        if device not in DEVICE_KINDS:
            raise ValueError(f"device must be one of {', '.join(DEVICE_KINDS)}, not {device!r}")
        self._requested = device
        self._probe = probe
        self._make_device = make_device
        self._download = download
        self._device: Device | None = None
        self._info: DeviceInfo | None = None

    def _kind(self, found: Probe) -> str:
        if self._requested == "auto":
            return "cuda" if found.cuda else "cpu"
        if self._requested == "cuda" and not found.cuda:
            raise SeparatorUnavailable("no CUDA device found: set A3SEP_DEVICE=cpu to separate "
                                       "on the CPU (much slower)")
        return self._requested

    def preflight(self) -> None:
        found = self._probe()
        if not found.torch:
            raise SeparatorUnavailable("torch is not installed: this runs inside the A³ "
                                       "separator image only")
        if not found.msst:
            raise SeparatorUnavailable(f"the MSST checkout is missing at {MSST_DIR}")
        kind = self._kind(found)
        self._device = self._make_device(kind)
        if kind == "cuda":
            self._info = DeviceInfo("cuda", found.gpu_name, found.gpu_memory_gb)
        else:
            self._info = DeviceInfo("cpu", "cpu", None)

    def device_info(self) -> DeviceInfo:
        if self._info is not None:
            return self._info
        if self._requested == "cpu":
            return DeviceInfo("cpu", "cpu", None)
        return DeviceInfo("cuda", "", None)

    def separate(self, audio: np.ndarray, sample_rate: int, model_set: str,
                 on_stage: StageFn = _ignore) -> Separation:
        if self._device is None:
            self.preflight()
        return separate_audio(audio, sample_rate, model_set, self._device, on_stage=on_stage,
                              download=self._download)
