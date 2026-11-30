# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared pieces of the service tests: a clock, a separator that can be held, audio files, a server."""
import hashlib
import http.client
import io
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from stemseparator.remote.registry import MODEL_SETS
from stemseparator.remote.separate_local import model_stage
from stemseparator.separator import Separation

WAIT_SECONDS = 10.0


def epoch(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


class FakeClock:
    def __init__(self, start: str = "2026-11-30T20:00:00Z"):
        self._now = epoch(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def set(self, text: str) -> None:
        with self._lock:
            self._now = epoch(text)

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds


class Gate:
    """The separator stops at a model until the test opens its gate."""

    def __init__(self):
        self.reached = threading.Event()
        self.opened = threading.Event()

    def pass_through(self) -> None:
        self.reached.set()
        if not self.opened.wait(WAIT_SECONDS):
            raise TimeoutError("the test never opened the gate")


def noise_stems(frames: int, loud_first: bool = False, peak: float = 0.5,
                channels: int = 2) -> np.ndarray:
    """Four deterministic stems; `loud_first` fills stem 1 with noise (a FLAC that stays large)."""
    rng = np.random.default_rng(7)
    stems = np.zeros((4, frames, channels), dtype=np.float32)
    for n in range(4):
        tone = np.sin(2 * np.pi * (110 * (n + 1)) * np.arange(frames) / 44100)
        stems[n] = (0.1 * tone)[:, None]
    if loud_first:
        stems[0] = rng.uniform(-peak, peak, (frames, channels)).astype(np.float32)
    else:
        stems[0, 0, 0] = peak
    return stems


class HeldSeparator:
    """Reports the stages separate_local would report, can be held at a model, then returns
    `stems` (or raises `error` at model `fail_at`)."""

    def __init__(self, stems: np.ndarray | None = None, gpu_seconds: float = 571.3,
                 gpu: str = "NVIDIA A10", residual_db: float = -112.4,
                 hold_at: tuple[int, ...] = (), fail_at: int | None = None,
                 error: Exception | None = None, download_error: Exception | None = None,
                 stem_names: tuple[str, ...] | None = None, sample_rate: int = 44100):
        self.stems = noise_stems(441) if stems is None else stems
        self.gpu_seconds = gpu_seconds
        self.gpu = gpu
        self.residual_db = residual_db
        self.gates = {index: Gate() for index in hold_at}
        self.fail_at = fail_at
        self.error = error
        self.download_error = download_error
        self.stem_names = stem_names
        self.sample_rate = sample_rate
        self.calls: list[tuple[tuple[int, ...], int, str]] = []
        self.finished = threading.Event()

    def preflight(self) -> None:
        return None

    def gate(self, index: int) -> Gate:
        return self.gates[index]

    def separate(self, audio, sample_rate, model_set, on_stage=lambda text, progress: None):
        self.calls.append((audio.shape, sample_rate, model_set))
        try:
            return self._separate(model_set, on_stage)
        finally:
            self.finished.set()

    def _separate(self, model_set, on_stage) -> Separation:
        models = MODEL_SETS[model_set].models
        if self.download_error is not None:
            text, _ = model_stage(model_set, models[0])
            on_stage(f"{text}: downloading weights", 0.0)
            raise self.download_error
        for index, model in enumerate(models):
            on_stage(*model_stage(model_set, model))
            if index in self.gates:
                self.gates[index].pass_through()
            if index == self.fail_at:
                raise self.error
        names = self.stem_names or MODEL_SETS[model_set].stem_names
        return Separation(self.stems, self.gpu_seconds, self.gpu, self.sample_rate,
                          self.residual_db, names)


def wav_bytes(seconds: float = 0.5, rate: int = 44100, channels: int = 2,
              subtype: str = "PCM_16", fmt: str = "WAV") -> bytes:
    frames = int(seconds * rate)
    tone = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frames) / rate)
    audio = np.repeat(tone[:, None], channels, axis=1).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format=fmt, subtype=subtype)
    return buffer.getvalue()


def silent_flac(seconds: float, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((int(seconds * rate), 1), np.float32), rate, format="FLAC",
             subtype="PCM_16")
    return buffer.getvalue()


def padded_flac(seconds: float, total_bytes: int, rate: int = 8000) -> bytes:
    """A FLAC of `seconds` silence grown to exactly `total_bytes` with PADDING metadata blocks,
    so a test can upload a file of a fixture's size without decoding that much audio."""
    data = silent_flac(seconds, rate)
    position, blocks = 4, []
    while True:
        header = data[position]
        length = int.from_bytes(data[position + 1:position + 4], "big")
        blocks.append((header & 0x7F, data[position + 4:position + 4 + length]))
        position += 4 + length
        if header & 0x80:
            break
    frames = data[position:]
    missing = total_bytes - 4 - sum(4 + len(body) for _, body in blocks) - len(frames)
    while missing > 0:
        length = min(missing - 4, (1 << 24) - 1)
        blocks.append((1, bytes(length)))
        missing -= 4 + length
    out = bytearray(b"fLaC")
    for index, (kind, body) in enumerate(blocks):
        out.append((0x80 if index == len(blocks) - 1 else 0) | kind)
        out += len(body).to_bytes(3, "big") + body
    out += frames
    assert len(out) == total_bytes, len(out)
    return bytes(out)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TempFolder:
    def __init__(self):
        self.path = Path(tempfile.mkdtemp(prefix="a3sep-test-"))

    def remove(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def wait_until(predicate, seconds: float = WAIT_SECONDS) -> None:
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.005)


class Client:
    """One request per connection; returns (status, headers with lower-case names, body)."""

    def __init__(self, port: int, token: str | None = None):
        self.port = port
        self.token = token

    def request(self, method: str, path: str, headers: dict | None = None,
                body: bytes | None = None, auth: bool = True):
        all_headers = dict(headers or {})
        if auth and self.token is not None and "Authorization" not in all_headers:
            all_headers["Authorization"] = f"Bearer {self.token}"
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=WAIT_SECONDS)
        try:
            connection.request(method, path, body=body, headers=all_headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, data
        finally:
            connection.close()

