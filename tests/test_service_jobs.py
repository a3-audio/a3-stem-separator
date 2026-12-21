# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The job store on its own: states, queue, idempotency, timeouts, files. No HTTP, no torch."""
import io
import re
import stat
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from stemseparator.audio_io import HEADROOM_PEAK
from stemseparator.separator import SeparatorError
from stemseparator.service import jobs
from stemseparator.service.jobs import ApiError, CreateRequest, IncompleteBody, JobStore, Limits
from tests.service_support import (
    FakeClock, HeldSeparator, TempFolder, noise_stems, sha256, silent_flac, wait_until, wav_bytes)

SMALL = Limits(chunk_bytes=4096)


def request_for(data: bytes, model_set: str = "space4", fmt: str = "wav") -> CreateRequest:
    digest = sha256(data)
    return CreateRequest.parse({"model_set": model_set, "bytes": len(data), "sha256": digest,
                                "format": fmt}, f"{digest}:{model_set}")


class Reader:
    def __init__(self, data: bytes):
        self.stream = io.BytesIO(data)

    def __call__(self, size: int) -> bytes:
        return self.stream.read(size)


class StoreTestCase(unittest.TestCase):
    limits = SMALL

    def setUp(self):
        self.folder = TempFolder()
        self.addCleanup(self.folder.remove)
        self.clock = FakeClock()
        self.separator = HeldSeparator()
        self.free = [1 << 40]
        self.store = self.make_store()

    def make_store(self, **kwargs):
        store = JobStore(self.folder.path, self.separator, self.limits, clock=self.clock,
                         free_bytes=lambda: self.free[0], **kwargs)
        store.mark_ready()
        self.addCleanup(store.close)
        return store

    def assertApiError(self, status, code, function, *args):
        with self.assertRaises(ApiError) as caught:
            function(*args)
        self.assertEqual((caught.exception.status, caught.exception.code), (status, code),
                         caught.exception.message)
        return caught.exception

    def upload_all(self, job_id, data, chunk=None):
        chunk = chunk or self.limits.chunk_bytes
        offset = 0
        while offset < len(data):
            piece = data[offset:offset + chunk]
            last = offset + len(piece) - 1
            offset = self.store.upload(job_id, f"bytes {offset}-{last}/{len(data)}", len(piece),
                                       Reader(piece))
        return offset

    def queued_job(self, data=None, model_set="space4"):
        data = wav_bytes() if data is None else data
        job, _ = self.store.create(request_for(data, model_set))
        self.upload_all(job["job"], data)
        return job["job"], self.store.start(job["job"])

    def run_to_end(self, job_id):
        wait_until(lambda: self.store.status(job_id)["state"] in ("done", "failed"))
        return self.store.status(job_id)


class CreateRequestTest(unittest.TestCase):
    good = {"model_set": "space4", "bytes": 10, "sha256": "a" * 64, "format": "flac"}

    def parse(self, body, key=None):
        if key is None and isinstance(body, dict):
            key = f"{body.get('sha256')}:{body.get('model_set')}"
        return CreateRequest.parse(body, key)

    def test_a_good_body_parses(self):
        request = self.parse(self.good)
        self.assertEqual((request.model_set, request.bytes, request.sha256, request.format),
                         ("space4", 10, "a" * 64, "flac"))

    def test_malformed_bodies_are_bad_requests(self):
        cases = [[], "x", {**self.good, "bytes": True}, {**self.good, "bytes": "10"},
                 {**self.good, "bytes": 1.5}, {**self.good, "sha256": "A" * 64},
                 {**self.good, "sha256": "a" * 63}, {**self.good, "format": 3},
                 {k: v for k, v in self.good.items() if k != "format"},
                 {**self.good, "model_set": None}, {**self.good, "bytes": 0}]
        for body in cases:
            with self.subTest(body=body):
                with self.assertRaises(ApiError) as caught:
                    self.parse(body)
                self.assertEqual(caught.exception.code, "bad_request")

    def test_idempotency_key_must_be_sha_and_set_of_this_body(self):
        for key in ("", f"{'a' * 64}", f"{'b' * 64}:space4", f"{'a' * 64}:space5"):
            with self.subTest(key=key):
                with self.assertRaises(ApiError) as caught:
                    CreateRequest.parse(self.good, key)
                self.assertEqual(caught.exception.code, "bad_request")
        with self.assertRaises(ApiError):
            CreateRequest.parse(self.good, None)


class CreateTest(StoreTestCase):
    def test_new_job_is_uploading_with_an_idle_expiry(self):
        job, created = self.store.create(request_for(wav_bytes()))
        self.assertTrue(created)
        self.assertRegex(job["job"], r"^j_[0-9a-f]{32}$")
        self.assertEqual(job, {"job": job["job"], "kind": "separate", "state": "uploading",
                               "chunk_bytes": 4096,
                               "upload_offset": 0, "expires_at": "2026-11-30T20:10:00Z"})

    def test_the_job_folder_is_private(self):
        job, _ = self.store.create(request_for(wav_bytes()))
        folders = [p for p in self.folder.path.rglob("*") if p.is_dir()]
        self.assertTrue(folders)
        for folder in folders + [self.store.root]:
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700, folder)

    def test_same_key_same_body_finds_the_job(self):
        data = wav_bytes()
        first, _ = self.store.create(request_for(data))
        again, created = self.store.create(request_for(data))
        self.assertFalse(created)
        self.assertEqual(again, first)

    def test_same_key_other_body_is_wrong_state(self):
        data = wav_bytes()
        self.store.create(request_for(data))
        other = CreateRequest.parse({"model_set": "space4", "bytes": len(data) + 1,
                                     "sha256": sha256(data), "format": "wav"},
                                    f"{sha256(data)}:space4")
        self.assertApiError(409, "wrong_state", self.store.create, other)
        other_format = request_for(data, fmt="flac")
        self.assertApiError(409, "wrong_state", self.store.create, other_format)

    def test_limits_and_registry_are_checked_in_order(self):
        big = CreateRequest.parse({"model_set": "space5", "bytes": 600_000_000, "sha256": "a" * 64,
                                   "format": "mp3"}, f"{'a' * 64}:space5")
        error = self.assertApiError(413, "too_large", self.store.create, big)
        self.assertEqual(error.message, "the track is larger than 536870912 bytes")
        fmt = CreateRequest.parse({"model_set": "space5", "bytes": 10, "sha256": "a" * 64,
                                   "format": "mp3"}, f"{'a' * 64}:space5")
        error = self.assertApiError(415, "unsupported_format", self.store.create, fmt)
        self.assertEqual(error.message, "MP3 is not supported: use FLAC, WAV or AIFF")
        unknown = CreateRequest.parse({"model_set": "space5", "bytes": 10, "sha256": "a" * 64,
                                       "format": "flac"}, f"{'a' * 64}:space5")
        error = self.assertApiError(422, "unknown_model_set", self.store.create, unknown)
        self.assertEqual(error.message, "unknown model set 'space5'")

    def test_warming_up_until_ready(self):
        store = JobStore(self.folder.path, self.separator, self.limits, clock=self.clock,
                         free_bytes=lambda: 1 << 40)
        self.addCleanup(store.close)
        error = self.assertApiError(503, "warming_up", store.create, request_for(wav_bytes()))
        self.assertEqual(error.headers, {"Retry-After": "30"})
        self.assertTrue(error.transient)
        store.mark_ready()
        store.create(request_for(wav_bytes()))

    def test_no_space_when_the_disk_cannot_hold_upload_and_stems(self):
        data = wav_bytes()
        self.free[0] = len(data) * jobs.DISK_RESERVE_FACTOR - 1
        self.assertApiError(507, "no_space", self.store.create, request_for(data))
        self.free[0] = len(data) * jobs.DISK_RESERVE_FACTOR
        self.store.create(request_for(data))

    def test_busy_when_the_queue_is_full_but_an_existing_job_is_still_found(self):
        self.limits = Limits(chunk_bytes=4096, max_queued_jobs=1)
        self.separator = HeldSeparator(hold_at=(0,))
        self.store = self.make_store()
        self.store.start_worker()
        running, _ = self.queued_job(wav_bytes(0.1))
        wait_until(lambda: self.store.status(running)["state"] == "running")
        queued_data = wav_bytes(0.2)
        queued, _ = self.queued_job(queued_data)
        error = self.assertApiError(429, "busy", self.store.create, request_for(wav_bytes(0.3)))
        self.assertEqual(error.headers, {"Retry-After": "60"})
        found, created = self.store.create(request_for(queued_data))
        self.assertEqual((found["job"], created), (queued, False))
        self.separator.gate(0).opened.set()


class UploadTest(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.data = wav_bytes(0.2)
        self.job = self.store.create(request_for(self.data))[0]["job"]
        self.total = len(self.data)

    def put(self, first, last, body=None, total=None, length=None):
        body = self.data[first:last + 1] if body is None else body
        total = self.total if total is None else total
        length = len(body) if length is None else length
        return self.store.upload(self.job, f"bytes {first}-{last}/{total}", length, Reader(body))

    def test_chunks_in_order_advance_the_offset(self):
        self.assertEqual(self.put(0, 4095), 4096)
        self.assertEqual(self.store.upload_offset(self.job), 4096)
        self.assertEqual(self.put(4096, 8191), 8192)

    def test_unknown_job(self):
        self.assertApiError(404, "unknown_job", self.store.upload, "j_" + "0" * 32,
                            "bytes 0-0/1", 1, Reader(b"x"))
        self.assertApiError(404, "unknown_job", self.store.upload_offset, "j_" + "0" * 32)

    def test_malformed_ranges_are_bad_requests(self):
        cases = [None, "bytes 0-9", "bytes=0-9/10", "bytes 9-0/" + str(self.total),
                 f"bytes 0-{self.total}/{self.total}", f"bytes 0-9/{self.total + 1}",
                 "bytes -1-9/10", "items 0-9/10"]
        for header in cases:
            with self.subTest(header=header):
                self.assertApiError(400, "bad_request", self.store.upload, self.job, header, 10,
                                    Reader(self.data[:10]))

    def test_content_length_must_be_the_range_length(self):
        self.assertApiError(400, "bad_request", self.put, 0, 9, None, None, 9)
        self.assertApiError(400, "bad_request", self.store.upload, self.job,
                            f"bytes 0-9/{self.total}", None, Reader(self.data[:10]))

    def test_a_chunk_above_chunk_bytes_is_too_large(self):
        error = self.assertApiError(413, "too_large", self.put, 0, 4096)
        self.assertEqual(error.message, "the chunk is larger than 4096 bytes")

    def test_a_repeated_chunk_is_accepted_and_ignored(self):
        self.put(0, 4095)
        self.put(4096, 8191)
        reader = Reader(b"z" * 4096)
        self.assertEqual(self.store.upload(self.job, f"bytes 0-4095/{self.total}", 4096, reader),
                         8192)
        self.assertEqual(reader.stream.tell(), 4096, "the ignored body is read off the wire")

    def test_a_gap_or_overlap_is_offset_mismatch_with_the_offset(self):
        self.put(0, 4095)
        for first, last in ((8192, 9000), (4000, 5000)):
            with self.subTest(first=first):
                error = self.assertApiError(409, "offset_mismatch", self.put, first, last)
                self.assertEqual(error.headers, {"Upload-Offset": "4096"})
                self.assertEqual(error.message, "the chunk must start at byte 4096")
                self.assertTrue(error.transient)

    def test_a_short_body_does_not_count(self):
        with self.assertRaises(IncompleteBody):
            self.put(0, 4095, body=self.data[:1000], length=4096)
        self.assertEqual(self.store.upload_offset(self.job), 0)
        self.assertEqual(self.put(0, 4095), 4096)

    def test_every_chunk_resets_the_idle_timer(self):
        self.clock.advance(300)
        self.put(0, 4095)
        self.assertEqual(self.store.status(self.job)["expires_at"], "2026-11-30T20:15:00Z")

    def test_upload_after_start_is_wrong_state(self):
        self.upload_all(self.job, self.data)
        self.store.start(self.job)
        self.assertApiError(409, "wrong_state", self.put, 0, 9)

    def test_a_full_disk_is_no_space(self):
        with mock.patch.object(jobs, "_write_at", side_effect=OSError(28, "No space left")):
            self.assertApiError(507, "no_space", self.put, 0, 4095)
        self.assertEqual(self.store.upload_offset(self.job), 0)


class StartTest(StoreTestCase):
    def created(self, data, fmt="wav", declared_sha=None):
        digest = declared_sha or sha256(data)
        request = CreateRequest.parse({"model_set": "space4", "bytes": len(data), "sha256": digest,
                                       "format": fmt}, f"{digest}:space4")
        job = self.store.create(request)[0]["job"]
        self.upload_all(job, data)
        return job

    def test_start_before_all_bytes_is_wrong_state(self):
        data = wav_bytes(0.2)
        job = self.store.create(request_for(data))[0]["job"]
        self.store.upload(job, f"bytes 0-4095/{len(data)}", 4096, Reader(data[:4096]))
        error = self.assertApiError(409, "wrong_state", self.store.start, job)
        self.assertEqual(error.message, f"not all bytes have arrived (4096 of {len(data)})")

    def test_start_queues_with_the_header_length(self):
        data = wav_bytes(0.5)
        job = self.created(data)
        status = self.store.start(job)
        self.assertEqual(status, {
            "job": job, "kind": "separate", "state": "queued", "stage": "queued", "progress": 0.0,
            "queue_position": 0, "upload_offset": len(data), "audio_seconds": 0.5,
            "model_set": "space4", "partial_analysis": None, "result": None, "error": None,
            "expires_at": None})

    def test_start_again_returns_the_status_and_queues_once(self):
        job = self.created(wav_bytes())
        first = self.store.start(job)
        self.assertEqual(self.store.start(job), first)
        self.assertEqual(self.store.queued_ids(), [job])

    def test_checksum_mismatch_deletes_the_job(self):
        job = self.created(wav_bytes(), declared_sha="0" * 64)
        error = self.assertApiError(409, "checksum_mismatch", self.store.start, job)
        self.assertTrue(error.transient)
        self.assertApiError(404, "unknown_job", self.store.status, job)

    def test_formats_by_header_not_by_name(self):
        cases = [(b"ID3\x03" + bytes(2000), "flac", "MP3 is not supported: use FLAC, WAV or AIFF"),
                 (wav_bytes(), "flac", "the file is WAV, not the declared FLAC"),
                 (wav_bytes(channels=3), "wav", "3 channels: only mono or stereo is supported"),
                 (bytes(3000), "wav", "the file is not FLAC, WAV or AIFF audio"),
                 (wav_bytes(0.0), "wav", "no audio")]
        for data, fmt, message in cases:
            with self.subTest(message):
                job = self.created(data, fmt)
                error = self.assertApiError(415, "unsupported_format", self.store.start, job)
                self.assertEqual(error.message, message)
                self.assertApiError(404, "unknown_job", self.store.status, job)

    def test_wav_variants_and_aiff_are_accepted(self):
        cases = [(wav_bytes(), "wav"), (wav_bytes(subtype="FLOAT"), "wav"),
                 (wav_bytes(fmt="AIFF"), "aiff"), (wav_bytes(fmt="FLAC"), "flac"),
                 (wav_bytes(fmt="RF64"), "wav"), (wav_bytes(channels=1, rate=22050), "wav")]
        for data, fmt in cases:
            with self.subTest(fmt=fmt, size=len(data)):
                self.assertEqual(self.store.start(self.created(data, fmt))["state"], "queued")

    def test_too_long_deletes_the_job(self):
        job = self.created(silent_flac(1500.0), "flac")
        error = self.assertApiError(422, "too_long", self.store.start, job)
        self.assertEqual(error.message, "the track is 1500.0 s long; the limit is 1200 s")
        self.assertApiError(404, "unknown_job", self.store.status, job)

    def test_header_error_text_carries_no_path(self):
        job = self.created(bytes(3000), "wav")
        error = self.assertApiError(415, "unsupported_format", self.store.start, job)
        self.assertNotIn(str(self.folder.path), error.message)


class WorkerTest(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.store.start_worker()

    def test_done_writes_four_24bit_flac_stems_with_hashes(self):
        job, _ = self.queued_job()
        status = self.run_to_end(job)
        self.assertEqual(status["state"], "done")
        self.assertEqual((status["stage"], status["progress"], status["queue_position"]),
                         ("done", 1.0, None))
        result = status["result"]
        self.assertEqual(result["stem_names"], ["low", "tops", "music", "vocals"])
        self.assertEqual([f["n"] for f in result["files"]], [1, 2, 3, 4])
        for item in result["files"]:
            stem = self.store.stem(job, item["n"])
            data = stem.path.read_bytes()
            self.assertEqual((len(data), sha256(data)), (item["bytes"], item["sha256"]))
            info = sf.info(stem.path)
            self.assertEqual((info.format, info.subtype, info.samplerate, info.channels),
                             ("FLAC", "PCM_24", 44100, 2))
            self.assertEqual(stem.name, item["name"])
        self.assertEqual((result["sample_rate"], result["gain"], result["gpu_seconds"],
                          result["gpu"], result["residual_db"]),
                         (44100, 1.0, 571.3, "NVIDIA A10", -112.4))
        self.assertEqual(status["expires_at"], "2026-11-30T21:00:00Z")

    def test_hot_stems_are_lowered_and_gain_says_by_how_much(self):
        self.separator.stems = noise_stems(441, peak=1.5)
        job, _ = self.queued_job()
        result = self.run_to_end(job)["result"]
        self.assertAlmostEqual(result["gain"], HEADROOM_PEAK / 1.5, places=6)
        audio, _ = sf.read(self.store.stem(job, 1).path)
        self.assertLessEqual(float(np.max(np.abs(audio))), 1.0)

    def test_minus_infinity_residual_is_null(self):
        self.separator.residual_db = float("-inf")
        job, _ = self.queued_job()
        self.assertIsNone(self.run_to_end(job)["result"]["residual_db"])

    def test_the_upload_is_freed_once_separated(self):
        job, _ = self.queued_job()
        self.run_to_end(job)
        self.assertFalse(any(p.name.startswith("upload") for p in self.store.root.rglob("*")))
        self.assertEqual(self.store.upload_offset(job), self.store.status(job)["upload_offset"])

    def test_mono_is_decoded_to_stereo_before_separation(self):
        job, _ = self.queued_job(wav_bytes(0.1, channels=1))
        self.run_to_end(job)
        self.assertEqual(self.separator.calls[0][0], (4410, 2))

    def test_stems_of_a_done_job_only(self):
        self.separator = HeldSeparator(hold_at=(0,))
        self.store = self.make_store()
        self.store.start_worker()
        job, _ = self.queued_job()
        error = self.assertApiError(409, "wrong_state", self.store.stem, job, 1)
        self.assertRegex(error.message, r"^the job is (queued|running), not done$")
        self.separator.gate(0).opened.set()

    def test_a_done_job_keeps_its_key(self):
        data = wav_bytes()
        job, _ = self.queued_job(data)
        self.run_to_end(job)
        found, created = self.store.create(request_for(data))
        self.assertEqual((found["job"], found["state"], created), (job, "done", False))


class QueueTest(StoreTestCase):
    def test_jobs_run_one_at_a_time_in_start_order_with_positions(self):
        self.separator = HeldSeparator(hold_at=(0,))
        self.store = self.make_store()
        self.store.start_worker()
        first, _ = self.queued_job(wav_bytes(0.1))
        wait_until(lambda: self.store.status(first)["state"] == "running")
        second, status = self.queued_job(wav_bytes(0.2))
        third, status3 = self.queued_job(wav_bytes(0.3))
        self.assertEqual((status["queue_position"], status3["queue_position"]), (0, 1))
        self.assertEqual(self.store.status(first)["queue_position"], 0)
        self.separator.gate(0).opened.set()
        for job in (first, second, third):
            self.run_to_end(job)
        self.assertEqual([call[0][0] for call in self.separator.calls], [4410, 8820, 13230])


class FailureTest(StoreTestCase):
    def failed(self, **separator):
        self.separator = HeldSeparator(**separator)
        self.store = self.make_store()
        self.store.start_worker()
        self.clock.set("2026-11-30T20:23:40Z")
        job, _ = self.queued_job()
        status = self.run_to_end(job)
        self.assertEqual(status["state"], "failed")
        self.assertEqual((status["progress"], status["result"], status["queue_position"],
                          status["expires_at"]), (0.0, None, None, "2026-11-30T21:23:40Z"))
        return status

    def assertFailure(self, status, code, message, transient, stage):
        self.assertEqual(status["error"], {"code": code, "message": message,
                                           "transient": transient})
        self.assertEqual(status["stage"], stage)

    def test_separator_error_keeps_its_transient_flag(self):
        for transient in (True, False):
            with self.subTest(transient=transient):
                status = self.failed(fail_at=0, error=SeparatorError("boom", transient=transient))
                self.assertFailure(status, "separation_failed", "the separator failed: boom",
                                   transient, "model 1/3 (scnet_xl_ihf)")

    def test_weights_download(self):
        from stemseparator.remote.separate_local import WeightsDownloadFailed
        status = self.failed(download_error=WeightsDownloadFailed("scnet_xl_ihf"))
        self.assertFailure(status, "weights_download_failed",
                           "could not download the weights for scnet_xl_ihf", True,
                           "model 1/3 (scnet_xl_ihf): downloading weights")

    def test_gpu_out_of_memory_by_type_name_without_torch(self):
        OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        status = self.failed(fail_at=1, error=OutOfMemoryError("CUDA out of memory. Tried ..."))
        self.assertFailure(status, "gpu_out_of_memory", "the GPU ran out of memory for this track",
                           False, "model 2/3 (mdx23c_drumsep_6stem)")

    def test_anything_else_is_internal_and_logged_without_its_text(self):
        with self.assertLogs("stemseparator.service", "ERROR") as logs:
            status = self.failed(fail_at=0, error=RuntimeError("/secret/path/track.flac"))
        self.assertFailure(status, "internal", "internal error in the worker", True,
                           "model 1/3 (scnet_xl_ihf)")
        self.assertNotIn("/secret/path", "\n".join(logs.output))

    def test_broken_output(self):
        stems = noise_stems(441)
        stems[2, 5, 0] = np.nan
        status = self.failed(stems=stems)
        self.assertFailure(status, "broken_output",
                           "the separator returned broken audio (NaN or infinite samples)", False,
                           "writing stems")

    def test_wrong_shape_or_names_are_broken_output(self):
        for kwargs in ({"stems": noise_stems(441)[:3]}, {"stem_names": ("a", "b", "c", "D")},
                       {"sample_rate": 48000}, {"stems": noise_stems(441, channels=1)}):
            with self.subTest(kwargs=list(kwargs)):
                status = self.failed(**kwargs)
                self.assertEqual(status["error"]["code"], "broken_output")

    def test_stems_out_of_range(self):
        refusal = ValueError("stems still exceed full scale after lowering")
        with mock.patch.object(jobs, "lower_to_avoid_clipping", side_effect=refusal):
            status = self.failed()
        self.assertFailure(status, "stems_out_of_range",
                           "stems still exceed full scale after lowering", False, "writing stems")

    def test_undecodable(self):
        def broken(path):
            raise RuntimeError(f"cannot read {path}")
        self.separator = HeldSeparator()
        self.store = self.make_store(decode=broken)
        self.store.start_worker()
        job, _ = self.queued_job()
        status = self.run_to_end(job)
        self.assertFailure(status, "undecodable", "the audio cannot be decoded", False, "decoding")

    def test_failed_jobs_release_their_key(self):
        data = wav_bytes()
        self.separator = HeldSeparator(fail_at=0, error=SeparatorError("boom", transient=True))
        self.store = self.make_store()
        self.store.start_worker()
        job, _ = self.queued_job(data)
        self.run_to_end(job)
        again, created = self.store.create(request_for(data))
        self.assertTrue(created)
        self.assertNotEqual(again["job"], job)

    def test_stem_files_of_a_failed_job_are_removed(self):
        self.failed(stems=np.full((4, 441, 2), np.inf, dtype=np.float32))
        self.assertFalse(any(p.suffix == ".flac" for p in self.store.root.rglob("*")))


class CancelTest(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.separator = HeldSeparator(hold_at=(1,))
        self.store = self.make_store()
        self.store.start_worker()

    def test_delete_unknown_is_fine(self):
        self.store.delete("j_" + "0" * 32)

    def test_cancel_while_running_shows_cancelled_until_the_worker_stops(self):
        data = wav_bytes()
        job, _ = self.queued_job(data)
        self.assertTrue(self.separator.gate(1).reached.wait(5))
        self.clock.set("2026-11-30T20:23:40Z")
        self.store.delete(job)
        status = self.store.status(job)
        self.assertEqual((status["state"], status["stage"], status["progress"],
                          status["queue_position"], status["expires_at"]),
                         ("cancelled", "cancelled", 0.33, None, "2026-11-30T21:23:40Z"))
        self.assertEqual(status["error"], {"code": "cancelled", "message": "the job was cancelled",
                                           "transient": False})
        again, created = self.store.create(request_for(data))
        self.assertTrue(created, "a cancelled job releases its key")
        self.separator.gate(1).opened.set()
        wait_until(lambda: self._gone(job))
        self.assertFalse((self.store.root / job).exists())

    def test_cancel_while_queued_removes_it_from_the_queue(self):
        first, _ = self.queued_job(wav_bytes(0.1))
        second, _ = self.queued_job(wav_bytes(0.2))
        self.store.delete(second)
        self.assertTrue(self._gone(second))
        self.assertEqual(self.store.queued_ids(), [])
        self.separator.gate(1).opened.set()
        self.run_to_end(first)
        self.assertEqual(len(self.separator.calls), 1)

    def test_delete_while_uploading_and_after_done(self):
        job = self.store.create(request_for(wav_bytes()))[0]["job"]
        self.store.delete(job)
        self.assertTrue(self._gone(job))
        self.separator.gate(1).opened.set()
        done, _ = self.queued_job()
        self.run_to_end(done)
        self.store.delete(done)
        self.assertTrue(self._gone(done))
        self.assertEqual(list(self.store.root.iterdir()), [])

    def _gone(self, job):
        try:
            self.store.status(job)
        except ApiError as error:
            return error.code == "unknown_job"
        return False


class TimeoutTest(StoreTestCase):
    def test_a_run_past_the_job_timeout_fails_and_stops_at_the_next_model(self):
        self.separator = HeldSeparator(hold_at=(1,))
        self.store = self.make_store()
        self.store.start_worker()
        job, _ = self.queued_job()
        self.assertTrue(self.separator.gate(1).reached.wait(5))
        self.clock.advance(1800)
        self.store.sweep()
        status = self.store.status(job)
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["error"], {"code": "separation_timeout",
                                           "message": "the separation took longer than 1800 s",
                                           "transient": True})
        self.assertEqual(status["stage"], "model 2/3 (mdx23c_drumsep_6stem)")
        self.separator.gate(1).opened.set()
        self.assertTrue(self.separator.finished.wait(5))
        wait_until(lambda: self.store.idle())
        self.assertEqual(self.store.status(job)["state"], "failed")
        self.assertFalse(any(p.suffix == ".flac" for p in self.store.root.rglob("*")))

    def test_the_stage_callback_also_notices_the_deadline(self):
        stopped = []
        self.separator = HeldSeparator(hold_at=(0,))
        self.store = self.make_store()
        self.store.start_worker()
        job, _ = self.queued_job()
        self.assertTrue(self.separator.gate(0).reached.wait(5))
        self.clock.advance(1801)
        self.separator.gate(0).opened.set()
        wait_until(lambda: self.store.idle())
        stopped.append(self.store.status(job)["error"]["code"])
        self.assertEqual(stopped, ["separation_timeout"])
        self.assertEqual(len(self.separator.calls), 1)


class RetentionTest(StoreTestCase):
    def test_an_idle_upload_is_deleted(self):
        job = self.store.create(request_for(wav_bytes()))[0]["job"]
        self.clock.advance(599)
        self.store.sweep()
        self.assertEqual(self.store.status(job)["state"], "uploading")
        self.clock.advance(1)
        self.assertApiError(404, "unknown_job", self.store.status, job)
        self.assertEqual(list(self.store.root.iterdir()), [])

    def test_a_finished_job_is_deleted_after_the_ttl(self):
        self.store.start_worker()
        job, _ = self.queued_job()
        self.run_to_end(job)
        self.clock.advance(3599)
        self.assertEqual(self.store.status(job)["state"], "done")
        self.clock.advance(1)
        self.assertApiError(404, "unknown_job", self.store.stem, job, 1)
        self.assertEqual(list(self.store.root.iterdir()), [])


class RestartTest(StoreTestCase):
    def test_a_new_store_knows_no_jobs_and_starts_from_an_empty_private_folder(self):
        job = self.store.create(request_for(wav_bytes()))[0]["job"]
        old_root = self.store.root
        self.store.close()
        jobs.remove_stale_roots(self.folder.path)
        self.assertFalse(old_root.exists())
        store = self.make_store()
        self.assertApiError(404, "unknown_job", store.status, job)
        self.assertNotEqual(store.root, old_root)
        store.create(request_for(wav_bytes()))

    def test_stale_cleanup_touches_only_its_own_folders(self):
        mine = self.folder.path / "a3sep-old"
        mine.mkdir()
        other = self.folder.path / "keep-me"
        other.mkdir()
        jobs.remove_stale_roots(self.folder.path, keep=self.store.root)
        self.assertFalse(mine.exists())
        self.assertTrue(other.exists())
        self.assertTrue(self.store.root.exists())


class JobIdsTest(StoreTestCase):
    def test_ids_are_unique_and_never_paths(self):
        ids = {self.store.create(request_for(wav_bytes(0.01 * (n + 1))))[0]["job"]
               for n in range(20)}
        self.assertEqual(len(ids), 20)
        for job in ids:
            self.assertTrue(re.fullmatch(r"j_[0-9a-f]{32}", job))
        for bad in ("../x", "..", "j_/../../etc", "", "a" * 65):
            self.assertApiError(404, "unknown_job", self.store.status, bad)


if __name__ == "__main__":
    unittest.main()
