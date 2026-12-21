# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Jobs of the separation service (API v1, sections 3-8): states, queue, files and one worker.

No HTTP and no torch: the HTTP layer turns ApiError into responses, the separator is injected.
Jobs live in this process only; a restart forgets them (the API's documented behaviour).
"""
import errno
import hashlib
import logging
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import json

import numpy as np

from stemseparator import audio_io, transport
from stemseparator.analysis.analyze import validate_result
from stemseparator.analysis.track import ROLE_OF_STEM, ROLES
from stemseparator.audio_io import (
    UndecodableError, lower_to_avoid_clipping, unsupported_format_message, write_stem_24bit)
from stemseparator.pipeline import MAX_SECONDS, OUTPUT_SAMPLE_RATE
from stemseparator.remote.registry import MODEL_SETS
from stemseparator.remote.separate_local import WeightsDownloadFailed
from stemseparator.separator import SeparatorError

log = logging.getLogger("stemseparator.service")

UPLOADING, QUEUED, RUNNING, DONE, FAILED, CANCELLED = (
    "uploading", "queued", "running", "done", "failed", "cancelled")
TERMINAL = (DONE, FAILED, CANCELLED)
SEPARATE, ANALYZE, PREPARE = "separate", "analyze", "prepare"
KINDS = (SEPARATE, ANALYZE, PREPARE)
# A prepare job's progress: the separation fills 0..0.9, then the stems and the events.
PREPARE_SEPARATION_SHARE = 0.9
PREPARE_EVENTS_PROGRESS = 0.95
MIX_CHANNELS = (1, 2)
STEM_UPLOAD_CHANNELS = (8,)  # four stereo stems, side by side, for the analyze job
FORMATS = ("flac", "wav", "aiff")
_HEADER_FORMATS = {"FLAC": "flac", "WAV": "wav", "WAVEX": "wav", "RF64": "wav", "AIFF": "aiff"}
STEM_COUNT = 4
STEM_CHANNELS = 2
ROOT_PREFIX = "a3sep-"
# Free disk a new job needs, in multiples of its upload: the upload plus four stems, each
# suspected no larger than the track (24-bit FLAC of a 16/24-bit source).
DISK_RESERVE_FACTOR = 5
BUSY_RETRY_SECONDS = 60
WARMING_UP_RETRY_SECONDS = 30
_COPY_BYTES = 1 << 20
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
_NO_SPACE = (errno.ENOSPC, errno.EDQUOT)
# Header errors whose text may carry the server's own path; they get a fixed message instead.
_PATH_BEARING = ("cannot be decoded", "cannot be read")


@dataclass(frozen=True)
class Limits:
    max_seconds: float = MAX_SECONDS
    max_upload_bytes: int = 512 * 1024 * 1024
    chunk_bytes: int = 32 * 1024 * 1024
    upload_idle_seconds: int = 600
    job_timeout_seconds: int = 1800
    result_ttl_seconds: int = 3600
    max_queued_jobs: int = 8


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, transient: bool = False,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.transient = transient
        self.headers = headers or {}


def bad_request(message: str) -> ApiError:
    return ApiError(400, "bad_request", message)


def not_found() -> ApiError:
    return ApiError(404, "not_found", "no such resource")


def unknown_job() -> ApiError:
    return ApiError(404, "unknown_job",
                    "no such job: it expired, was deleted, or the server restarted", True)


def wrong_state(message: str) -> ApiError:
    return ApiError(409, "wrong_state", message)


def unsupported_format(message: str) -> ApiError:
    return ApiError(415, "unsupported_format", message)


def no_space() -> ApiError:
    return ApiError(507, "no_space", "no disk space for the upload", True)


class IncompleteBody(Exception):
    """The request body ended (or stalled) before its Content-Length: nothing of it counts."""


class JobFailure(Exception):
    def __init__(self, code: str, message: str, transient: bool):
        super().__init__(message)
        self.code = code
        self.message = message
        self.transient = transient


class _Stopped(Exception):
    """The job was cancelled or timed out while the worker ran it."""


def _field(body: dict, name: str, kind: type, word: str):
    value = body.get(name)
    # bool is an int subclass: `"bytes": true` must not pass as 1.
    if not isinstance(value, kind) or isinstance(value, bool):
        raise bad_request(f"'{name}' is missing or not {word}")
    return value


def _stem_names(value) -> tuple[str, ...] | None:
    """None (the upload is the mix) or four names, one per role, in channel-pair order."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise bad_request("'stems' must be null or a list of four stem names")
    roles = [ROLE_OF_STEM.get(name) for name in value]
    if len(value) != len(ROLES) or sorted(map(str, roles)) != sorted(ROLES):
        raise bad_request(f"'stems' must name one stem for each of {', '.join(ROLES)} "
                          f"(names: {', '.join(ROLE_OF_STEM)})")
    return tuple(value)


@dataclass(frozen=True)
class CreateRequest:
    model_set: str | None  # None for an analysis
    bytes: int
    sha256: str
    format: str
    kind: str = SEPARATE
    stems: tuple[str, ...] | None = None  # an analysis of stems: their names, in channel order

    @property
    def key(self) -> str:
        if self.kind == ANALYZE:
            return f"{self.sha256}:{ANALYZE}"
        if self.kind == PREPARE:
            return f"{self.sha256}:{PREPARE}:{self.model_set}"
        return f"{self.sha256}:{self.model_set}"

    @property
    def channels(self) -> tuple[int, ...]:
        return STEM_UPLOAD_CHANNELS if self.stems is not None else MIX_CHANNELS

    @classmethod
    def parse(cls, body, key: str | None) -> "CreateRequest":
        if not isinstance(body, dict):
            raise bad_request("the body is not a JSON object")
        kind = body.get("kind") or SEPARATE  # absent or null: a v1.0 client separates
        if kind not in KINDS:
            raise bad_request(f"'kind' must be one of {', '.join(KINDS)}")
        if kind == ANALYZE:
            if body.get("model_set") is not None:
                raise bad_request("an analysis takes no 'model_set'")
            model_set, stems = None, _stem_names(body.get("stems"))
        else:
            if body.get("stems") is not None:
                raise bad_request("'stems' belongs to an analysis of stems")
            model_set, stems = _field(body, "model_set", str, "a string"), None
        request = cls(model_set=model_set,
                      bytes=_field(body, "bytes", int, "an integer"),
                      sha256=_field(body, "sha256", str, "a string"),
                      format=_field(body, "format", str, "a string"),
                      kind=kind, stems=stems)
        if request.bytes < 1:
            raise bad_request("'bytes' must be at least 1")
        if not _SHA256.match(request.sha256):
            raise bad_request("'sha256' must be 64 lower-case hex digits")
        if key != request.key:
            raise bad_request("Idempotency-Key must be <sha256>:<model_set> of this body "
                              "(<sha256>:analyze for an analysis, <sha256>:prepare:<model_set> "
                              "for a prepare job)")
        return request


@dataclass(frozen=True)
class StemFile:
    path: Path
    name: str
    size: int
    sha256: str


@dataclass(eq=False)
class Job:
    id: str
    key: str
    model_set: str | None
    size: int
    sha256: str
    format: str
    folder: Path
    touched: float
    kind: str = SEPARATE
    stems: tuple[str, ...] | None = None
    state: str = UPLOADING
    stage: str = "uploading"
    progress: float = 0.0
    offset: int = 0
    audio_seconds: float | None = None
    result: dict | None = None
    error: dict | None = None
    finished_at: float | None = None
    deadline: float | None = None
    grid: dict | None = None  # a prepare job's grid document, once its grid thread is through
    partial: dict | None = None  # {bytes, sha256} of that document
    upload_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def upload_path(self) -> Path:
        # The declared format as suffix: audio_io's header checks go by it.
        return self.folder / f"upload.{self.format}"

    def stem_path(self, n: int) -> Path:
        return self.folder / f"{n}.flac"

    @property
    def analysis_path(self) -> Path:
        return self.folder / "analysis.json"

    @property
    def grid_path(self) -> Path:
        """A prepare job's grid document; the final one goes to analysis_path."""
        return self.folder / "grid.json"

    @property
    def channels(self) -> tuple[int, ...]:
        return STEM_UPLOAD_CHANNELS if self.stems is not None else MIX_CHANNELS


def rfc3339(seconds: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(seconds)))


def _read_some(read: Callable[[int], bytes], size: int) -> bytes:
    try:
        piece = read(size)
    except OSError as error:  # a socket timeout or reset while the client sends
        raise IncompleteBody from error
    if not piece:
        raise IncompleteBody
    return piece


def drain(read: Callable[[int], bytes], length: int) -> None:
    while length > 0:
        length -= len(_read_some(read, min(length, _COPY_BYTES)))


def _write_at(path: Path, offset: int, length: int, read: Callable[[int], bytes]) -> None:
    with open(path, "r+b") as file:
        file.seek(offset)
        while length > 0:
            piece = _read_some(read, min(length, _COPY_BYTES))
            file.write(piece)
            length -= len(piece)


def _file_digest(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as file:
        while block := file.read(_COPY_BYTES):
            digest.update(block)
            size += len(block)
    return size, digest.hexdigest()


def _is_out_of_memory(error: BaseException) -> bool:
    # torch.OutOfMemoryError (torch.cuda.OutOfMemoryError), matched by name: no torch import here.
    return any(kind.__name__ == "OutOfMemoryError" for kind in type(error).__mro__)


def classify(error: Exception) -> JobFailure:
    if isinstance(error, JobFailure):
        return error
    if isinstance(error, WeightsDownloadFailed):
        return JobFailure("weights_download_failed", str(error), True)
    if _is_out_of_memory(error):
        return JobFailure("gpu_out_of_memory", "the GPU ran out of memory for this track", False)
    if isinstance(error, SeparatorError):
        return JobFailure("separation_failed", f"the separator failed: {error}", error.transient)
    # The type and the frames only: an exception's text may name paths on this server.
    log.error("internal error in the worker (%s)\n%s", type(error).__name__,
              "".join(traceback.format_tb(error.__traceback__)))
    return JobFailure("internal", "internal error in the worker", True)


def remove_stale_roots(data_root: Path, keep: Path | None = None) -> None:
    """Folders of earlier server processes: their jobs are gone with the process."""
    if not data_root.is_dir():
        return
    for child in data_root.iterdir():
        if child == keep or child.is_symlink() or not child.is_dir():
            continue
        if child.name.startswith(ROOT_PREFIX):
            shutil.rmtree(child, ignore_errors=True)


def _broken(message: str) -> JobFailure:
    return JobFailure("broken_output", message, False)


def _checked_stems(separation) -> tuple[np.ndarray, tuple[str, ...]]:
    stems = np.asarray(separation.stems)
    if stems.ndim != 3 or stems.shape[0] != STEM_COUNT or stems.shape[2] != STEM_CHANNELS:
        raise _broken("the separator returned stems of the wrong shape")
    names = tuple(separation.stem_names)
    if (len(names) != STEM_COUNT or len(set(names)) != STEM_COUNT
            or not all(transport.is_stem_name(name) for name in names)):
        raise _broken("the separator returned unusable stem names")
    if separation.sample_rate != OUTPUT_SAMPLE_RATE:
        raise _broken(f"the separator returned {separation.sample_rate} Hz, "
                      f"not {OUTPUT_SAMPLE_RATE} Hz")
    try:
        transport.reject_non_finite(stems)
    except SeparatorError as error:
        raise _broken(str(error)) from None
    return stems, names


def _lowered_stems(separation) -> tuple[np.ndarray, tuple[str, ...], float]:
    stems, names = _checked_stems(separation)
    try:
        lowered, gain = lower_to_avoid_clipping(stems)
    except ValueError as error:
        raise JobFailure("stems_out_of_range", str(error), False) from None
    return lowered, names, float(gain)


def _separation_result(separation, names: tuple[str, ...], files: list[dict],
                       gain: float) -> dict:
    return {"stem_names": list(names), "files": files, "sample_rate": OUTPUT_SAMPLE_RATE,
            "gain": gain, "gpu_seconds": float(separation.gpu_seconds),
            "gpu": str(separation.gpu), "residual_db": _json_number(separation.residual_db),
            "analysis": None}


def _analysis_text(result: dict) -> bytes:
    """The document as served; a result that breaks the contract is broken_output."""
    try:
        validate_result(result)
        return json.dumps(result, allow_nan=False).encode("utf-8")
    except ValueError as error:
        raise _broken(str(error)) from None


def _analysis_entry(text: bytes, result: dict) -> dict:
    return {"bytes": len(text), "sha256": hashlib.sha256(text).hexdigest(),
            "events": len(result["events"])}


def _json_number(value: float) -> float | None:
    """-inf (an exact or silent mix) has no JSON form: null."""
    value = float(value)
    return value if math.isfinite(value) else None


class JobStore:
    def __init__(self, data_root: Path, separator, limits: Limits = Limits(),
                 clock: Callable[[], float] = time.time,
                 free_bytes: Callable[[], int] | None = None,
                 decode: Callable[[Path], tuple[np.ndarray, int]] = audio_io.decode_audio,
                 analyzer=None):
        data_root = Path(data_root)
        data_root.mkdir(parents=True, exist_ok=True)
        # mkdtemp: a fresh folder, mode 0700, for this process alone.
        self.root = Path(tempfile.mkdtemp(prefix=ROOT_PREFIX, dir=data_root))
        self.limits = limits
        self._separator = separator
        self._analyzer = analyzer  # None: this server takes no analyze jobs
        self._clock = clock
        self._free_bytes = free_bytes or (lambda: shutil.disk_usage(self.root).free)
        self._decode = decode
        self._lock = threading.Condition()
        self._jobs: dict[str, Job] = {}
        self._keys: dict[str, str] = {}
        self._queue: deque[str] = deque()
        self._running: Job | None = None
        self._trash: list[Path] = []
        self._ready = threading.Event()
        self._closing = False
        self._worker: threading.Thread | None = None

    # -- life cycle

    def mark_ready(self) -> None:
        self._ready.set()

    def start_worker(self) -> None:
        self._worker = threading.Thread(target=self._work, name="a3sep-worker", daemon=True)
        self._worker.start()

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._lock.notify_all()
        if self._worker is not None:
            # A separation in progress cannot be interrupted; the thread is a daemon.
            self._worker.join(timeout=1.0)
        shutil.rmtree(self.root, ignore_errors=True)

    def idle(self) -> bool:
        with self._lock:
            return self._running is None and not self._queue

    def queued_ids(self) -> list[str]:
        with self._lock:
            return list(self._queue)

    def sweep(self) -> None:
        with self._session():
            pass

    # -- the API's operations

    def create(self, request: CreateRequest) -> tuple[dict, bool]:
        """(job body, True) for a new job; (body, False) for the job this key already names."""
        with self._session():
            self._check_create_limits(request)
            existing = self._jobs.get(self._keys.get(request.key, ""))
            if existing is not None:
                if ((existing.size, existing.format, existing.stems)
                        != (request.bytes, request.format, request.stems)):
                    raise wrong_state("this Idempotency-Key names a job with another body")
                return self._job_body(existing), False
            self._check_capacity(request)
            job = self._new_job(request)
            return self._job_body(job), True

    def upload_offset(self, job_id: str) -> int:
        with self._session():
            return self._job(job_id).offset

    def upload(self, job_id: str, content_range: str | None, content_length: int | None,
               read: Callable[[int], bytes]) -> int:
        """Stores one chunk; returns the new Upload-Offset. Raises before reading the body on
        any refusal, so the caller knows the body is still on the wire."""
        with self._session():
            job = self._uploading_job(job_id)
        first, last = self._chunk_range(job, content_range, content_length)
        with job.upload_lock:
            with self._session():
                job = self._uploading_job(job_id)
                offset = job.offset
            if last < offset:
                drain(read, last - first + 1)
                return offset
            if first != offset:
                raise ApiError(409, "offset_mismatch", f"the chunk must start at byte {offset}",
                               True, {"Upload-Offset": str(offset)})
            self._store_chunk(job, first, last, read)
            with self._session():
                job = self._uploading_job(job_id)
                job.offset = last + 1
                job.touched = self._clock()
                return job.offset

    def start(self, job_id: str) -> dict:
        with self._session():
            job = self._job(job_id)
        with job.upload_lock:
            with self._session():
                job = self._job(job_id)
                if job.state != UPLOADING:
                    return self._status(job)
                if job.offset < job.size:
                    raise wrong_state(f"not all bytes have arrived ({job.offset} of {job.size})")
            try:
                seconds = self._checked_upload(job)
            except ApiError:
                self._discard(job)
                raise
            with self._session():
                job = self._uploading_job(job_id)
                job.state, job.stage, job.audio_seconds = QUEUED, "queued", seconds
                self._queue.append(job.id)
                self._lock.notify_all()
                return self._status(job)

    def status(self, job_id: str) -> dict:
        with self._session():
            return self._status(self._job(job_id))

    def stem(self, job_id: str, n: int) -> StemFile:
        if not 1 <= n <= STEM_COUNT:
            raise not_found()
        with self._session():
            job = self._job(job_id)
            if job.kind == ANALYZE:
                raise wrong_state("the job is an analysis: it has no stems")
            if job.state != DONE:
                raise wrong_state(f"the job is {job.state}, not done")
            item = job.result["files"][n - 1]
            return StemFile(job.stem_path(n), item["name"], item["bytes"], item["sha256"])

    def analysis(self, job_id: str) -> Path:
        with self._session():
            job = self._job(job_id)
            if job.kind == SEPARATE:
                raise wrong_state("the job is a separation, not an analysis")
            if job.kind == PREPARE and job.state == RUNNING:
                if job.partial is None:
                    raise wrong_state("the job is running and its grid is not ready")
                return job.grid_path
            if job.state != DONE:
                raise wrong_state(f"the job is {job.state}, not done")
            return job.analysis_path

    def delete(self, job_id: str) -> None:
        with self._session():
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job is self._running and job.state == RUNNING:
                # The worker stops at the next model; until then GET shows the job cancelled.
                self._finish_as(job, CANCELLED, {"code": "cancelled",
                                                 "message": "the job was cancelled",
                                                 "transient": False})
                job.stage = "cancelled"
                return
            self._forget(job)

    # -- checks

    def _check_create_limits(self, request: CreateRequest) -> None:
        if request.kind in (ANALYZE, PREPARE) and self._analyzer is None:
            raise bad_request(f"this server does not run {request.kind} jobs")
        if request.bytes > self.limits.max_upload_bytes:
            raise ApiError(413, "too_large",
                           f"the track is larger than {self.limits.max_upload_bytes} bytes")
        if request.format not in FORMATS:
            raise unsupported_format(unsupported_format_message(request.format.upper()))
        if request.kind != ANALYZE and request.model_set not in MODEL_SETS:
            raise ApiError(422, "unknown_model_set", f"unknown model set '{request.model_set}'")

    def _check_capacity(self, request: CreateRequest) -> None:
        if not self._ready.is_set():
            raise ApiError(503, "warming_up", "the server is starting", True,
                           {"Retry-After": str(WARMING_UP_RETRY_SECONDS)})
        if self._free_bytes() < request.bytes * DISK_RESERVE_FACTOR:
            raise no_space()
        if len(self._queue) >= self.limits.max_queued_jobs:
            raise ApiError(429, "busy", "the queue is full", True,
                           {"Retry-After": str(BUSY_RETRY_SECONDS)})

    def _chunk_range(self, job: Job, content_range: str | None,
                     content_length: int | None) -> tuple[int, int]:
        match = _CONTENT_RANGE.match(content_range or "")
        if not match:
            raise bad_request("Content-Range must be 'bytes <first>-<last>/<total>'")
        first, last, total = (int(group) for group in match.groups())
        if total != job.size or last < first or last >= total:
            raise bad_request(f"Content-Range does not fit a file of {job.size} bytes")
        if content_length != last - first + 1:
            raise bad_request("Content-Length is not the length of the Content-Range")
        if last - first + 1 > self.limits.chunk_bytes:
            raise ApiError(413, "too_large",
                           f"the chunk is larger than {self.limits.chunk_bytes} bytes")
        return first, last

    def _store_chunk(self, job: Job, first: int, last: int, read) -> None:
        try:
            _write_at(job.upload_path, first, last - first + 1, read)
        except IncompleteBody:
            raise
        except OSError as error:
            if error.errno in _NO_SPACE:
                raise no_space() from None
            raise

    def _checked_upload(self, job: Job) -> float:
        """The bytes are the ones announced and the header is audio we take; its length."""
        size, digest = _file_digest(job.upload_path)
        if size != job.size or digest != job.sha256:
            raise ApiError(409, "checksum_mismatch",
                           "the uploaded bytes do not match the SHA-256 given at creation", True)
        try:
            info = audio_io.read_info(job.upload_path, job.channels)
        except UndecodableError as error:
            message = str(error)
            if message.startswith(_PATH_BEARING):
                message = "the file is not FLAC, WAV or AIFF audio"
            raise unsupported_format(message) from None
        if _HEADER_FORMATS[info.format] != job.format:
            raise unsupported_format(f"the file is {info.format}, not the declared "
                                     f"{job.format.upper()}")
        seconds = info.frames / info.samplerate
        if seconds > self.limits.max_seconds:
            raise ApiError(422, "too_long", f"the track is {seconds:.1f} s long; the limit is "
                                            f"{self.limits.max_seconds:g} s")
        return seconds

    # -- bookkeeping, all under self._lock

    @contextmanager
    def _session(self):
        """The lock, after dropping what expired; folders are removed once it is released."""
        try:
            with self._lock:
                self._sweep_locked()
                yield
        finally:
            self._empty_trash()

    def _empty_trash(self) -> None:
        with self._lock:
            folders, self._trash = self._trash, []
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)

    def _sweep_locked(self) -> None:
        now = self._clock()
        for job in list(self._jobs.values()):
            if job.state == UPLOADING and now >= job.touched + self.limits.upload_idle_seconds:
                self._forget(job)
            elif job.state == RUNNING and now >= job.deadline:
                self._time_out(job)
            elif job.state in TERMINAL and now >= job.finished_at + self.limits.result_ttl_seconds:
                self._forget(job)

    def _job(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise unknown_job()
        return job

    def _uploading_job(self, job_id: str) -> Job:
        job = self._job(job_id)
        if job.state != UPLOADING:
            raise wrong_state(f"the job is {job.state}, not uploading")
        return job

    def _new_job(self, request: CreateRequest) -> Job:
        job_id = f"j_{secrets.token_hex(16)}"
        folder = self.root / job_id
        folder.mkdir(mode=0o700)
        job = Job(job_id, request.key, request.model_set, request.bytes, request.sha256,
                  request.format, folder, touched=self._clock(), kind=request.kind,
                  stems=request.stems)
        os.close(os.open(job.upload_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        self._jobs[job_id] = job
        self._keys[job.key] = job_id
        return job

    def _release_key(self, job: Job) -> None:
        if self._keys.get(job.key) == job.id:
            del self._keys[job.key]

    def _forget(self, job: Job) -> None:
        self._jobs.pop(job.id, None)
        self._release_key(job)
        if job.id in self._queue:
            self._queue.remove(job.id)
        # The worker removes the folder of the job it runs when it lets go of it.
        if job is not self._running:
            self._trash.append(job.folder)

    def _discard(self, job: Job) -> None:
        with self._session():
            if self._jobs.get(job.id) is job:
                self._forget(job)

    def _finish_as(self, job: Job, state: str, error: dict | None) -> None:
        job.state, job.error, job.finished_at = state, error, self._clock()
        if state != DONE:
            self._release_key(job)

    def _time_out(self, job: Job) -> None:
        seconds = self.limits.job_timeout_seconds
        self._finish_as(job, FAILED, {"code": "separation_timeout",
                                      "message": f"the separation took longer than {seconds} s",
                                      "transient": True})
        job.progress = 0.0

    def _queue_position(self, job: Job) -> int | None:
        if job.state == QUEUED:
            return self._queue.index(job.id)
        return 0 if job.state == RUNNING else None

    def _expires_at(self, job: Job) -> str | None:
        if job.state == UPLOADING:
            return rfc3339(job.touched + self.limits.upload_idle_seconds)
        if job.state in TERMINAL:
            return rfc3339(job.finished_at + self.limits.result_ttl_seconds)
        return None

    def _job_body(self, job: Job) -> dict:
        return {"job": job.id, "kind": job.kind, "state": job.state,
                "chunk_bytes": self.limits.chunk_bytes,
                "upload_offset": job.offset, "expires_at": self._expires_at(job)}

    def _status(self, job: Job) -> dict:
        return {"job": job.id, "kind": job.kind, "state": job.state, "stage": job.stage,
                "progress": float(job.progress), "queue_position": self._queue_position(job),
                "upload_offset": job.offset, "audio_seconds": job.audio_seconds,
                "model_set": job.model_set,
                "partial_analysis": job.partial if job.state == RUNNING else None,
                "result": job.result, "error": job.error,
                "expires_at": self._expires_at(job)}

    # -- the worker

    def _work(self) -> None:
        while (job := self._take()) is not None:
            outcome = self._run(job)
            self._settle(job, outcome)

    def _take(self) -> Job | None:
        with self._lock:
            while not self._closing and not self._queue:
                self._lock.wait()
            if self._closing:
                return None
            job = self._jobs[self._queue.popleft()]
            job.state, job.stage, job.progress = RUNNING, "decoding", 0.0
            job.deadline = self._clock() + self.limits.job_timeout_seconds
            self._running = job
            return job

    def _run(self, job: Job) -> dict | JobFailure | None:
        try:
            return self._separate(job)
        except _Stopped:
            return None
        except Exception as error:
            return classify(error)

    def _separate(self, job: Job) -> dict:
        try:
            audio, sample_rate = self._decode(job.upload_path)
        except Exception:
            raise JobFailure("undecodable", "the audio cannot be decoded", False) from None
        self._still_running(job)
        if job.kind == ANALYZE:
            return self._analyze(job, audio, sample_rate)
        if job.kind == PREPARE:
            return self._prepare(job, audio, sample_rate)
        separation = self._separator.separate(audio, sample_rate, job.model_set,
                                              on_stage=self._stage_reporter(job))
        del audio
        self._still_running(job)
        with self._lock:
            job.stage = "writing stems"
        result = self._write_stems(job, separation)
        self._still_running(job)
        return result

    def _analyze(self, job: Job, audio: np.ndarray, sample_rate: int) -> dict:
        done = self._analyzer.analyze(audio, sample_rate, job.stems,
                                      on_stage=self._stage_reporter(job))
        del audio
        self._still_running(job)
        text = _analysis_text(done.result)
        job.analysis_path.write_bytes(text)
        return {"stem_names": None, "files": None, "sample_rate": None, "gain": None,
                "gpu_seconds": float(done.seconds), "gpu": str(done.device), "residual_db": None,
                "analysis": _analysis_entry(text, done.result)}

    def _prepare(self, job: Job, audio: np.ndarray, sample_rate: int) -> dict:
        """The separation on this thread, the grid of the original on a second one (API 1.2
        section 3.11); then the events from the written stems on that grid."""
        started = self._clock()
        grid_thread = threading.Thread(target=self._grid, args=(job, audio, sample_rate),
                                       name="a3sep-grid", daemon=True)
        grid_thread.start()
        try:
            separation = self._separator.separate(
                audio, sample_rate, job.model_set,
                on_stage=self._stage_reporter(job, PREPARE_SEPARATION_SHARE))
            del audio
            self._still_running(job)
            with self._lock:
                job.stage, job.progress = "writing stems", PREPARE_SEPARATION_SHARE
            stems, names, gain = _lowered_stems(separation)
            files = self._write_files(job, stems, names)
        finally:
            # The grid thread writes into the job's folder: it ends before the worker lets go.
            grid_thread.join()
        self._still_running(job)  # a failed grid has failed the job
        with self._lock:
            job.stage, job.progress = "events", PREPARE_EVENTS_PROGRESS
        done = self._analyzer.add_events(job.grid, stems, names, OUTPUT_SAMPLE_RATE,
                                         on_stage=self._stop_check(job))
        self._still_running(job)
        text = _analysis_text(done.result)
        job.analysis_path.write_bytes(text)
        result = _separation_result(separation, names, files, gain)
        result["gpu_seconds"] = float(self._clock() - started)
        result["analysis"] = _analysis_entry(text, done.result)
        return result

    def _grid(self, job: Job, audio: np.ndarray, sample_rate: int) -> None:
        """A prepare job's grid thread: success publishes the grid, failure fails the job."""
        try:
            done = self._analyzer.analyze_grid(audio, sample_rate,
                                               on_stage=self._stop_check(job))
            text = _analysis_text(done.result)
            self._still_running(job)
            job.grid_path.write_bytes(text)
        except _Stopped:
            return
        except Exception as error:
            failure = classify(error)
            with self._lock:
                if job.state == RUNNING:
                    self._finish_as(job, FAILED, {"code": failure.code,
                                                  "message": failure.message,
                                                  "transient": failure.transient})
                    job.progress = 0.0
            return
        with self._lock:
            job.grid = done.result
            job.partial = {"bytes": len(text), "sha256": hashlib.sha256(text).hexdigest()}

    def _still_running(self, job: Job) -> None:
        with self._lock:
            if job.state == RUNNING and self._clock() >= job.deadline:
                self._time_out(job)
            if job.state != RUNNING:
                raise _Stopped

    def _stage_reporter(self, job: Job, share: float = 1.0) -> Callable[[str, float], None]:
        def report(text: str, progress: float) -> None:
            self._still_running(job)
            with self._lock:
                job.stage, job.progress = text, round(progress * share, 2)
        return report

    def _stop_check(self, job: Job) -> Callable[[str, float], None]:
        """For work beside the separation: stops with the job, leaves its stage alone."""
        return lambda text, progress: self._still_running(job)

    def _write_stems(self, job: Job, separation) -> dict:
        stems, names, gain = _lowered_stems(separation)
        files = self._write_files(job, stems, names)
        return _separation_result(separation, names, files, gain)

    def _write_files(self, job: Job, stems: np.ndarray, names: tuple[str, ...]) -> list[dict]:
        files = []
        for n, (name, stem) in enumerate(zip(names, stems), start=1):
            write_stem_24bit(job.stem_path(n), stem, OUTPUT_SAMPLE_RATE)
            size, digest = _file_digest(job.stem_path(n))
            files.append({"n": n, "name": name, "bytes": size, "sha256": digest})
        return files

    def _settle(self, job: Job, outcome: dict | JobFailure | None) -> None:
        with self._lock:
            self._running = None
            if self._jobs.get(job.id) is not job:
                self._trash.append(job.folder)
            elif job.state == CANCELLED:
                self._forget(job)
            elif job.state != RUNNING:
                self._trash.append(job.folder)  # timed out: the record stays, the files go
            elif isinstance(outcome, dict):
                self._finish_as(job, DONE, None)
                job.stage, job.progress, job.result = "done", 1.0, outcome
                job.upload_path.unlink(missing_ok=True)
            else:
                failure = outcome or JobFailure("internal", "internal error in the worker", True)
                self._finish_as(job, FAILED, {"code": failure.code, "message": failure.message,
                                              "transient": failure.transient})
                job.progress = 0.0
                self._trash.append(job.folder)
            self._lock.notify_all()
        self._empty_trash()
