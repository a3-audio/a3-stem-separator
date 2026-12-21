# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The server produces every fixture of service/api-v1/examples/ for its case, and replays
transcript.json, transcript-analyze.json and transcript-prepare.json request by request through a
real socket.

What the fixtures leave open is bound, not ignored (api-v1.md section 11): the job id, the
SHA-256 placeholders of upload and stems, the stems' sizes (real FLAC files cannot have the
fixture's sizes) and `gain` (to 6 places). Everything else, times included, is compared exactly:
the server runs on a clock that starts at the fixtures' 2026-11-30T20:00:00Z.
"""
import copy
import io
import json
import re
import socket
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from stemseparator.audio_io import HEADROOM_PEAK
from stemseparator.remote.separate_local import WeightsDownloadFailed
from stemseparator.separator import SeparatorError
from stemseparator.service import jobs
from stemseparator.service.jobs import Limits
from tests.service_support import (
    TOKEN, Harness, HeldSeparator, noise_stems, padded_flac, sha256, silent_flac, wait_until)
from tests.test_service_analyze import FakeAnalyzer
from tests.test_service_prepare import PreparingAnalyzer

EXAMPLES = Path(__file__).resolve().parent.parent / "service" / "api-v1" / "examples"
FIXTURE_JOB = "j_7283f147d60d7eff2ad40e9c7bc915fb"
FIXTURE_UPLOAD_SHA = "a0c02a5d8ea63fbfaa84beaf7be73308eee0fd51ae33c97bc90681f599b7b510"
FIXTURE_UPLOAD_BYTES = 75_000_000
FIXTURE_GAIN = 0.8912509381337456
HELD_ALL = (0, 1, 2)

_upload = None


def upload_bytes() -> bytes:
    """664 s of silence (the fixtures' audio_seconds) in exactly the fixtures' 75,000,000 bytes."""
    global _upload
    if _upload is None:
        _upload = padded_flac(664.0, FIXTURE_UPLOAD_BYTES)
    return _upload


def load(name: str) -> dict:
    return json.loads((EXAMPLES / name).read_text(encoding="utf-8"))


def content_range(header: str) -> tuple[int, int]:
    first, last = re.fullmatch(r"bytes (\d+)-(\d+)/\d+", header).groups()
    return int(first), int(last)


def piece_of(range_header: str, size: int) -> tuple[int, int]:
    """(first, last) a single-range request gets from a file of `size` bytes (section 3.8)."""
    first, last = re.fullmatch(r"bytes=(\d+)-(\d+)", range_header).groups()
    return int(first), min(int(last), size - 1)


def transcript_stems() -> np.ndarray:
    """Stem 1 is noise large enough that its FLAC needs two download pieces (> chunk_bytes),
    with one sample at the peak that makes lower_to_avoid_clipping return the fixture's gain."""
    stems = noise_stems(5_800_000, loud_first=True, peak=1.0)
    stems[0, 0, 0] = np.float32(HEADROOM_PEAK / FIXTURE_GAIN)
    return stems


class Binding:
    """Fixture placeholders and the values this server run produced for them."""

    def __init__(self):
        self.strings: dict[str, str] = {FIXTURE_UPLOAD_SHA: sha256(upload_bytes())}
        self.sizes: dict[int, int] = {}  # fixture stem size -> real stem size
        self.stems: dict[int, tuple[int, int]] = {}  # n -> (fixture size, real size)
        self.gain: float | None = None

    def bind_job(self, fixture_id: str, actual_id: str) -> None:
        self.strings[fixture_id] = actual_id

    def bind_result(self, fixture: dict, actual: dict) -> None:
        for expected, real in zip(fixture["files"], actual["files"]):
            self.strings[expected["sha256"]] = real["sha256"]
            self.sizes[expected["bytes"]] = real["bytes"]
            self.stems[expected["n"]] = (expected["bytes"], real["bytes"])
        self.gain = actual["gain"]

    def text(self, value: str) -> str:
        for fixture, actual in self.strings.items():
            value = value.replace(fixture, actual)
        for fixture, actual in self.sizes.items():
            value = re.sub(rf"\b{fixture}\b", str(actual), value)
        return value

    def json(self, value):
        if isinstance(value, dict):
            return {key: self._field(key, item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.json(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value

    def _field(self, key, item):
        if key == "bytes" and isinstance(item, int) and item in self.sizes:
            return self.sizes[item]
        if key == "gain" and self.gain is not None:
            return self.gain
        return self.json(item)


class ExampleTestCase(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.binding = Binding()

    def server(self, **kwargs) -> Harness:
        self.harness = Harness(self, **kwargs)
        return self.harness

    def send(self, request: dict):
        headers = {name: self.binding.text(value)
                   for name, value in request.get("headers", {}).items()}
        path = self.binding.text(request["path"])
        body = None
        if "json" in request:
            body = json.dumps(self.binding.json(request["json"])).encode()
        elif "binary" in request:
            body = self.request_body(request, headers)
        return self.harness.request(request["method"], path, headers, body, auth=False)

    def request_body(self, request, headers) -> bytes:
        if "Content-Range" in headers:
            first, last = content_range(headers["Content-Range"])
            return upload_bytes()[first:last + 1]
        body = request["binary"]["note"].split("the 11 bytes ", 1)[1].split(" (", 1)[0].encode()
        assert len(body) == request["binary"]["bytes"], body
        return body

    def check(self, label, expected: dict, actual, stem_file: bytes | None = None):
        status, headers, body = actual
        self.assertEqual(status, expected["status"], f"{label}: {body[:300]!r}")
        for name, value in expected.get("headers", {}).items():
            self.assertEqual(headers.get(name.lower()), self.expected_header(name, value),
                             f"{label}: header {name}")
        if "json" in expected:
            actual_json = json.loads(body)
            if expected.get("shape") == "status" and actual_json.get("result"):
                self.assertAlmostEqual(actual_json["result"]["gain"],
                                       expected["json"]["result"]["gain"], places=6, msg=label)
            self.assertEqual(actual_json, self.binding.json(expected["json"]), label)
        elif "binary" in expected:
            self.assertEqual(len(body), int(headers["content-length"]), label)
        else:
            self.assertEqual(body, b"", label)
        return status, headers, body

    def expected_header(self, name, value):
        return self.binding.text(value)

    def run_example(self, name, **binding):
        example = load(name)
        for fixture, actual in binding.items():
            self.binding.bind_job(fixture, actual)
        return self.check(name, example["response"], self.send(example["request"]))


class TranscriptTest(ExampleTestCase):
    def test_replay(self):
        transcript = load("transcript.json")
        separator = HeldSeparator(stems=transcript_stems(), hold_at=HELD_ALL)
        harness = self.server(separator=separator)
        stems: dict[int, bytearray] = {}
        for index, exchange in enumerate(transcript["exchanges"]):
            label = f"transcript #{index}: {exchange['description']}"
            request, expected = exchange["request"], exchange["response"]
            self.before(index, harness, separator)
            if expected["status"] is None:
                self.broken_chunk(request)
                continue
            actual = self.send(request)
            if request["path"] == "/v1/jobs" and index == 2:
                self.binding.bind_job(expected["json"]["job"], json.loads(actual[2])["job"])
            if expected.get("json", {}).get("result"):
                self.binding.bind_result(expected["json"]["result"],
                                         json.loads(actual[2])["result"])
            if "/stems/" in request["path"]:
                self.check_piece(label, request, expected, actual, stems)
                continue
            if request["path"] == "/v1/info":
                expected = self.info_as_the_registry_has_it(expected)
            self.check(label, expected, actual)
        self.assert_stems_whole(stems)

    def before(self, index, harness, separator):
        gates = separator.gates
        if index == 10:
            self.assertTrue(gates[0].reached.wait(10))
        elif index == 11:
            gates[0].opened.set()
            self.assertTrue(gates[1].reached.wait(10))
        elif index == 12:
            gates[1].opened.set()
            self.assertTrue(gates[2].reached.wait(10))
        elif index == 13:
            harness.clock.set("2026-11-30T20:23:40Z")
            gates[2].opened.set()
            harness.wait_idle()

    def broken_chunk(self, request):
        """Headers and half the chunk, then the connection drops: the chunk must not count."""
        headers = {name: self.binding.text(value) for name, value in request["headers"].items()}
        first, last = content_range(headers["Content-Range"])
        lines = [f"PUT {self.binding.text(request['path'])} HTTP/1.1", "Host: 127.0.0.1"]
        lines += [f"{name}: {value}" for name, value in headers.items()]
        head = ("\r\n".join(lines) + "\r\n\r\n").encode()
        half = upload_bytes()[first:first + (last - first + 1) // 2]
        with socket.create_connection(("127.0.0.1", self.harness.port), timeout=10) as sock:
            sock.sendall(head + half)

    def check_piece(self, label, request, expected, actual, stems):
        _, headers, body = actual
        n = int(request["path"].rsplit("/", 1)[1])
        fixture_size, real_size = self.binding.stems[n]
        # The helper reads the fixture as the server must: it reproduces the fixture's own headers.
        fixture_first, fixture_last = piece_of(request["headers"]["Range"], fixture_size)
        self.assertEqual(expected["headers"]["Content-Range"],
                         f"bytes {fixture_first}-{fixture_last}/{fixture_size}", label)
        self.assertEqual(int(expected["headers"]["Content-Length"]),
                         fixture_last - fixture_first + 1, label)
        first, last = piece_of(request["headers"]["Range"], real_size)
        expected = copy.deepcopy(expected)
        expected["headers"]["Content-Range"] = f"bytes {first}-{last}/{real_size}"
        expected["headers"]["Content-Length"] = str(last - first + 1)
        self.check(label, expected, actual)
        data = stems.setdefault(n, bytearray())
        self.assertEqual(len(data), first, f"{label}: pieces arrive in order")
        data += body

    def assert_stems_whole(self, stems):
        done = self.harness.store
        self.assertEqual(sorted(stems), [1, 2, 3, 4])
        self.assertGreater(len(stems[1]), Limits().chunk_bytes, "stem 1 needs two pieces")
        for n, data in stems.items():
            self.assertIn(sha256(bytes(data)), self.binding.strings.values(), f"stem {n}")
        self.assertTrue(done.idle())

    @staticmethod
    def info_as_the_registry_has_it(expected):
        """info.json/transcript #1 say specialist has no weights while space4 has them, but
        specialist's models are a subset of space4's (reported as a fixture inconsistency)."""
        expected = copy.deepcopy(expected)
        for item in expected["json"]["model_sets"]:
            if item["name"] == "specialist":
                assert item["weights_ready"] is False, "the fixture was fixed: drop this override"
                item["weights_ready"] = True
        return expected


class SimpleExamplesTest(ExampleTestCase):
    def test_health(self):
        self.server()
        self.run_example("health.json")

    def test_info(self):
        self.server()
        example = load("info.json")
        self.check("info.json", TranscriptTest.info_as_the_registry_has_it(example["response"]),
                   self.send(example["request"]))

    def test_job_created(self):
        self.server()
        example = load("job-created.json")
        actual = self.send(example["request"])
        self.binding.bind_job(FIXTURE_JOB, json.loads(actual[2])["job"])
        self.check("job-created.json", example["response"], actual)

    def test_job_existing_returns_the_queued_job(self):
        harness = self.server(worker=False)
        job = harness.started(upload_bytes())
        self.run_example("job-existing.json", **{FIXTURE_JOB: job})

    def test_upload_chunk_and_head(self):
        harness = self.server()
        job = harness.create(upload_bytes())
        self.run_example("upload-chunk.json", **{FIXTURE_JOB: job})
        self.run_example("upload-head.json")

    def test_start_accepted(self):
        harness = self.server(worker=False)
        job = harness.create(upload_bytes())
        harness.upload(job, upload_bytes())
        self.run_example("start-accepted.json", **{FIXTURE_JOB: job})

    def test_status_uploading(self):
        harness = self.server()
        job = harness.create(upload_bytes())
        harness.clock.set("2026-11-30T20:00:20Z")
        harness.upload(job, upload_bytes(), until=Limits().chunk_bytes)
        self.run_example("status-uploading.json", **{FIXTURE_JOB: job})

    def test_status_queued_one_ahead(self):
        harness = self.server(worker=False)
        harness.started(silent_flac(1.0))
        job = harness.started(upload_bytes())
        self.run_example("status-queued.json", **{FIXTURE_JOB: job})

    def test_status_running(self):
        separator = HeldSeparator(hold_at=(1,))
        harness = self.server(separator=separator)
        job = harness.started(upload_bytes())
        self.assertTrue(separator.gate(1).reached.wait(10))
        self.run_example("status-running.json", **{FIXTURE_JOB: job})
        separator.gate(1).opened.set()

    def test_status_done(self):
        separator = HeldSeparator(stems=transcript_stems()[:, :44100], hold_at=(2,))
        harness = self.server(separator=separator)
        job = harness.started(upload_bytes())
        self.assertTrue(separator.gate(2).reached.wait(10))
        harness.clock.set("2026-11-30T20:23:40Z")
        separator.gate(2).opened.set()
        harness.wait_idle()
        example = load("status-done.json")
        self.binding.bind_job(FIXTURE_JOB, job)
        actual = self.send(example["request"])
        self.binding.bind_result(example["response"]["json"]["result"],
                                 json.loads(actual[2])["result"])
        self.check("status-done.json", example["response"], actual)

    def test_status_cancelled(self):
        separator = HeldSeparator(hold_at=(1,))
        harness = self.server(separator=separator)
        job = harness.started(upload_bytes())
        self.assertTrue(separator.gate(1).reached.wait(10))
        harness.clock.set("2026-11-30T20:23:40Z")
        self.assertEqual(harness.request("DELETE", f"/v1/jobs/{job}")[0], 204)
        self.run_example("status-cancelled.json", **{FIXTURE_JOB: job})
        separator.gate(1).opened.set()
        harness.wait_idle()
        self.assertEqual(harness.request("GET", f"/v1/jobs/{job}")[0], 404)


ANALYZE_JOB = "j_" + sha256(b"analyze-job")[:32]
ANALYZE_UPLOAD_SHA = sha256(b"analyze-upload")


def analyze_upload() -> bytes:
    """8 s of silence as eight channels (four stereo stems), the fixtures' 2,872-byte FLAC."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((44100 * 8, 8), dtype=np.float32), 44100, format="FLAC",
             subtype="PCM_16")
    return buffer.getvalue()


class AnalyzeTranscriptTest(ExampleTestCase):
    """transcript-analyze.json (API 1.1) replayed; the analyzer returns analysis.json's body."""

    def test_replay(self):
        transcript = load("transcript-analyze.json")
        expected_analysis = load("analysis.json")["response"]["json"]
        harness = self.server(analyzer=FakeAnalyzer(expected_analysis))
        self.binding.strings[ANALYZE_UPLOAD_SHA] = sha256(analyze_upload())
        for index, exchange in enumerate(transcript["exchanges"]):
            label = f"transcript-analyze #{index}: {exchange['description']}"
            request, expected = exchange["request"], exchange["response"]
            if request["path"].endswith("/start"):
                harness.clock.set("2026-11-30T20:00:30Z")
            actual = self.send(request)
            if request["path"] == "/v1/jobs":
                self.binding.bind_job(ANALYZE_JOB, json.loads(actual[2])["job"])
            if request["path"].endswith("/start"):
                harness.wait_idle()
            self.check(label, expected, actual)
        self.assertEqual(load("analysis.json"), transcript["exchanges"][4])

    def request_body(self, request, headers) -> bytes:
        data = analyze_upload()
        self.assertEqual(len(data), request["binary"]["bytes"])
        return data


PREPARE_JOB = "j_" + sha256(b"prepare-job")[:32]
PREPARE_UPLOAD_SHA = sha256(b"prepare-upload")


def prepare_upload() -> bytes:
    """8 s of stereo silence, the fixtures' 1,306-byte FLAC: the original, uploaded once."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros((44100 * 8, 2), dtype=np.float32), 44100, format="FLAC",
             subtype="PCM_16")
    return buffer.getvalue()


class PrepareTranscriptTest(ExampleTestCase):
    """transcript-prepare.json (API 1.2) replayed: the grid thread and the separation are held
    at gates so every status of the transcript is reached in its order."""

    def test_replay(self):
        transcript = load("transcript-prepare.json")
        separator = HeldSeparator(hold_at=(0, 1))
        analyzer = PreparingAnalyzer(load("analysis.json")["response"]["json"], hold_grid=True)
        harness = self.server(separator=separator, analyzer=analyzer)
        self.binding.strings[PREPARE_UPLOAD_SHA] = sha256(prepare_upload())
        for index, exchange in enumerate(transcript["exchanges"]):
            label = f"transcript-prepare #{index}: {exchange['description']}"
            request, expected = exchange["request"], exchange["response"]
            self.before_prepare(index, harness, separator, analyzer)
            actual = self.send(request)
            if request["path"] == "/v1/jobs":
                self.binding.bind_job(PREPARE_JOB, json.loads(actual[2])["job"])
            if expected.get("json", {}).get("result"):
                self.binding.bind_result(expected["json"]["result"],
                                         json.loads(actual[2])["result"])
            self.check(label, expected, actual)

    def before_prepare(self, index, harness, separator, analyzer):
        if index == 2:
            harness.clock.set("2026-11-30T20:00:30Z")
        elif index == 3:
            self.assertTrue(separator.gate(0).reached.wait(10))
            self.assertTrue(analyzer.gate.reached.wait(10))
        elif index == 5:
            analyzer.gate.opened.set()
            wait_until(lambda: harness.store.status(self.job())["partial_analysis"] is not None)
            separator.gate(0).opened.set()
            self.assertTrue(separator.gate(1).reached.wait(10))
        elif index == 7:
            harness.clock.set("2026-11-30T20:09:30Z")
            separator.gate(1).opened.set()
            harness.wait_idle()

    def job(self) -> str:
        return self.binding.strings[PREPARE_JOB]

    def request_body(self, request, headers) -> bytes:
        data = prepare_upload()
        self.assertEqual(len(data), request["binary"]["bytes"])
        return data


OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})


class FailedExamplesTest(ExampleTestCase):
    def failed(self, name, separator=None, at="2026-11-30T20:23:40Z", **harness):
        harness = self.server(separator=separator or HeldSeparator(), **harness)
        harness.clock.set(at)
        job = harness.started(upload_bytes())
        harness.wait_idle()
        self.run_example(name, **{FIXTURE_JOB: job})

    def test_separation_failed(self):
        self.failed("status-failed-separation_failed.json",
                    HeldSeparator(fail_at=0, error=SeparatorError("boom", transient=True)))

    def test_internal(self):
        with self.assertLogs("stemseparator.service", "ERROR"):
            self.failed("status-failed-internal.json",
                        HeldSeparator(fail_at=0, error=RuntimeError("worker broke")))

    def test_gpu_out_of_memory(self):
        self.failed("status-failed-gpu_out_of_memory.json",
                    HeldSeparator(fail_at=1, error=OutOfMemoryError("CUDA out of memory")))

    def test_weights_download_failed(self):
        self.failed("status-failed-weights_download_failed.json",
                    HeldSeparator(download_error=WeightsDownloadFailed("scnet_xl_ihf")))

    def test_broken_output(self):
        stems = noise_stems(441)
        stems[1, 3, 1] = np.inf
        self.failed("status-failed-broken_output.json", HeldSeparator(stems=stems))

    def test_stems_out_of_range(self):
        with mock.patch.object(jobs, "lower_to_avoid_clipping", side_effect=ValueError(
                "stems still exceed full scale after lowering")):
            self.failed("status-failed-stems_out_of_range.json")

    def test_undecodable(self):
        def broken(path):
            raise RuntimeError("decoder error")
        self.failed("status-failed-undecodable.json", decode=broken)

    def test_separation_timeout(self):
        separator = HeldSeparator(hold_at=(2,))
        harness = self.server(separator=separator)
        harness.clock.set("2026-11-30T19:53:40Z")
        job = harness.started(upload_bytes())
        self.assertTrue(separator.gate(2).reached.wait(10))
        harness.clock.set("2026-11-30T20:23:40Z")
        self.run_example("status-failed-separation_timeout.json", **{FIXTURE_JOB: job})
        separator.gate(2).opened.set()
        harness.wait_idle()


class ErrorExamplesTest(ExampleTestCase):
    def test_bad_request(self):
        self.server()
        self.run_example("error-bad_request.json")

    def test_busy(self):
        harness = self.server(worker=False, limits=Limits(max_queued_jobs=1))
        harness.started(silent_flac(1.0))
        self.run_example("error-busy.json")

    def test_checksum_mismatch(self):
        harness = self.server()
        example = load("job-created.json")
        self.binding.strings.pop(FIXTURE_UPLOAD_SHA)  # declare the placeholder, send other bytes
        job = json.loads(self.send(example["request"])[2])["job"]
        harness.upload(job, upload_bytes())
        self.run_example("error-checksum_mismatch.json", **{FIXTURE_JOB: job})
        self.assertEqual(harness.request("GET", f"/v1/jobs/{job}")[0], 404)

    def test_internal(self):
        harness = self.server()
        job = harness.create(upload_bytes())
        with mock.patch.object(harness.store, "status", side_effect=KeyError("boom")), \
                self.assertLogs("stemseparator.service", "ERROR"):
            self.run_example("error-internal.json", **{FIXTURE_JOB: job})

    def test_method_not_allowed(self):
        self.server()
        self.run_example("error-method_not_allowed.json")

    def test_no_space(self):
        self.server(free_bytes=lambda: 0)
        self.run_example("error-no_space.json")

    def test_not_found(self):
        self.server()
        self.run_example("error-not_found.json")

    def test_offset_mismatch(self):
        harness = self.server()
        job = harness.create(upload_bytes())
        harness.upload(job, upload_bytes(), until=Limits().chunk_bytes)
        self.run_example("error-offset_mismatch.json", **{FIXTURE_JOB: job})

    def test_range_not_satisfiable(self):
        harness = self.server(separator=HeldSeparator(stems=noise_stems(4410)))
        job = harness.started(upload_bytes())
        harness.wait_idle()
        status = json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])
        size = status["result"]["files"][0]["bytes"]
        self.binding.sizes[40_000_000] = size
        self.run_example("error-range_not_satisfiable.json", **{FIXTURE_JOB: job})

    def test_too_large(self):
        self.server()
        self.run_example("error-too_large.json")

    def test_too_long(self):
        harness = self.server()
        data = silent_flac(1500.0)
        job = harness.create(data)
        harness.upload(job, data)
        self.run_example("error-too_long.json", **{FIXTURE_JOB: job})

    def test_unauthorized(self):
        self.server()
        self.run_example("error-unauthorized.json")

    def test_unknown_job(self):
        self.server()
        self.run_example("error-unknown_job.json")

    def test_unknown_model_set(self):
        self.server()
        self.run_example("error-unknown_model_set.json")

    def test_unsupported_format(self):
        harness = self.server()
        data = b"ID3\x04\x00\x00" + bytes(4090)
        job = harness.create(data)
        harness.upload(job, data)
        self.run_example("error-unsupported_format.json", **{FIXTURE_JOB: job})

    def test_warming_up(self):
        self.server(ready=False)
        self.run_example("error-warming_up.json")

    def test_wrong_state(self):
        harness = self.server()
        job = harness.create(upload_bytes())
        harness.upload(job, upload_bytes(), until=Limits().chunk_bytes)
        self.run_example("error-wrong_state.json", **{FIXTURE_JOB: job})


class CoverageTest(unittest.TestCase):
    def test_every_fixture_file_has_a_test_here(self):
        source = Path(__file__).read_text(encoding="utf-8")
        for path in sorted(EXAMPLES.glob("*.json")):
            with self.subTest(path.name):
                self.assertIn(f'"{path.name}"', source)

    def test_the_token_in_these_tests_is_the_fixtures_placeholder(self):
        self.assertIn("PLACEHOLDER", TOKEN)


if __name__ == "__main__":
    unittest.main()
