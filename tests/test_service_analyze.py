# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The analyze job (API v1.1): create, upload, run, fetch the analysis. No torch, no Beat This!."""
import io
import json
import unittest

import numpy as np
import soundfile as sf

from stemseparator.analysis.local import Analysis
from stemseparator.service.jobs import ApiError, CreateRequest
from tests.service_support import Harness, sha256, wait_until, wav_bytes
from tests.test_service_jobs import StoreTestCase

STEMS = ["low", "tops", "music", "vocals"]


def eight_channel_wav(seconds: float = 0.5, rate: int = 44100) -> bytes:
    frames = int(seconds * rate)
    audio = np.zeros((frames, 8), dtype=np.float32)
    audio[:, 0] = 0.25 * np.sin(2 * np.pi * 55 * np.arange(frames) / rate)
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def a_result(events: int = 1) -> dict:
    return {"schema": 1,
            "analyzer": {"name": "a3-analyze", "version": "1", "beats": "beat-this",
                         "events": "a3-features-1"},
            "tempo": {"bpm": 128.0, "confidence": 0.9},
            "beats": [0.0, 0.469, 0.938, 1.406, 1.875], "downbeats": [0.0, 1.875],
            "events": [{"kind": "drop", "start": 0.0, "end": 1.875, "start_bar": 0,
                        "end_bar": 1, "confidence": 0.8,
                        "evidence": {"bass_energy_rise_db": 12.0}}][:events],
            "cues": []}


class FakeAnalyzer:
    def __init__(self, result: dict | None = None, error: Exception | None = None):
        self.result = a_result() if result is None else result
        self.error = error
        self.calls = []

    def analyze(self, audio, sample_rate, stem_names, on_stage=lambda text, progress: None):
        self.calls.append((audio.shape, sample_rate, stem_names))
        on_stage("beats", 0.1)
        if self.error is not None:
            raise self.error
        return Analysis(self.result, 1.5, "NVIDIA A10")


def analyze_body(data: bytes, stems=STEMS, fmt: str = "wav") -> dict:
    return {"kind": "analyze", "model_set": None, "bytes": len(data), "sha256": sha256(data),
            "format": fmt, "stems": stems}


def analyze_request(data: bytes, stems=STEMS) -> CreateRequest:
    return CreateRequest.parse(analyze_body(data, stems), f"{sha256(data)}:analyze")


class CreateRequestKindTest(unittest.TestCase):
    def test_a_body_without_kind_is_a_separation(self):
        body = {"model_set": "space4", "bytes": 10, "sha256": "a" * 64, "format": "flac"}
        request = CreateRequest.parse(body, f"{'a' * 64}:space4")
        self.assertEqual((request.kind, request.stems), ("separate", None))

    def test_an_analysis_of_stems_and_of_a_mix(self):
        data = eight_channel_wav()
        request = analyze_request(data)
        self.assertEqual((request.kind, request.model_set, request.stems, request.key),
                         ("analyze", None, tuple(STEMS), f"{sha256(data)}:analyze"))
        self.assertIsNone(analyze_request(data, stems=None).stems)

    def test_refusals_are_bad_requests(self):
        data = eight_channel_wav()
        key = f"{sha256(data)}:analyze"
        cases = {
            "unknown kind": ({**analyze_body(data), "kind": "remix"}, key),
            "analysis with a model set": ({**analyze_body(data), "model_set": "space4"}, key),
            "three stems": (analyze_body(data, ["low", "tops", "vocals"]), key),
            "unknown stem": (analyze_body(data, ["low", "tops", "music", "piano"]), key),
            "a role twice": (analyze_body(data, ["low", "bass", "music", "vocals"]), key),
            "stems not a list": (analyze_body(data, "low"), key),
            "key of a model set": (analyze_body(data), f"{sha256(data)}:space4"),
            "stems on a separation": ({"model_set": "space4", "bytes": 10, "sha256": "a" * 64,
                                       "format": "flac", "stems": STEMS}, f"{'a' * 64}:space4"),
        }
        for name, (body, given) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ApiError) as caught:
                    CreateRequest.parse(body, given)
                self.assertEqual(caught.exception.code, "bad_request")


class AnalyzeStoreTest(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.analyzer = FakeAnalyzer()
        self.store = self.make_store(analyzer=self.analyzer)

    def started(self, data: bytes, stems=STEMS) -> str:
        job, created = self.store.create(analyze_request(data, stems))
        self.assertTrue(created)
        self.upload_all(job["job"], data)
        self.store.start(job["job"])
        return job["job"]

    def test_stems_are_analysed_and_the_result_kept(self):
        self.store.start_worker()
        data = eight_channel_wav()
        job = self.started(data)
        status = self.run_to_end(job)
        self.assertEqual((status["state"], status["kind"], status["model_set"]),
                         ("done", "analyze", None))
        self.assertEqual(self.analyzer.calls, [((22050, 8), 44100, tuple(STEMS))])
        analysis = status["result"]["analysis"]
        text = self.store.analysis(job).read_bytes()
        self.assertEqual(json.loads(text), a_result())
        self.assertEqual((analysis["bytes"], analysis["sha256"], analysis["events"]),
                         (len(text), sha256(text), 1))
        self.assertEqual(status["result"]["gpu_seconds"], 1.5)
        self.assertIsNone(status["result"]["files"])
        self.assertApiError(409, "wrong_state", self.store.stem, job, 1)

    def test_a_mix_is_analysed_without_stem_names(self):
        self.store.start_worker()
        job = self.started(wav_bytes(), stems=None)
        self.assertEqual(self.run_to_end(job)["state"], "done")
        self.assertEqual(self.analyzer.calls[0][1:], (44100, None))

    def test_channels_must_match_what_was_declared(self):
        for data, stems in ((wav_bytes(), STEMS), (eight_channel_wav(), None)):
            with self.subTest(stems=stems):
                job, _ = self.store.create(analyze_request(data, stems))
                self.upload_all(job["job"], data)
                self.assertApiError(415, "unsupported_format", self.store.start, job["job"])

    def test_a_separation_still_refuses_eight_channels(self):
        data = eight_channel_wav()
        digest = sha256(data)
        job, _ = self.store.create(CreateRequest.parse(
            {"model_set": "space4", "bytes": len(data), "sha256": digest, "format": "wav"},
            f"{digest}:space4"))
        self.upload_all(job["job"], data)
        self.assertApiError(415, "unsupported_format", self.store.start, job["job"])

    def test_a_separation_has_no_analysis(self):
        self.store.start_worker()
        job, _ = self.queued_job()
        status = self.run_to_end(job)
        self.assertEqual((status["kind"], status["result"]["analysis"]), ("separate", None))
        self.assertApiError(409, "wrong_state", self.store.analysis, job)

    def test_analysis_before_done_is_wrong_state(self):
        job, _ = self.store.create(analyze_request(eight_channel_wav()))
        self.assertApiError(409, "wrong_state", self.store.analysis, job["job"])

    def test_a_result_that_breaks_the_contract_is_broken_output(self):
        self.analyzer.result = {**a_result(), "schema": 2}
        self.store.start_worker()
        status = self.run_to_end(self.started(eight_channel_wav()))
        self.assertEqual(status["error"]["code"], "broken_output")

    def test_an_analyzer_crash_is_an_internal_job_error(self):
        self.analyzer.error = RuntimeError("boom /secret/path")
        self.store.start_worker()
        status = self.run_to_end(self.started(eight_channel_wav()))
        self.assertEqual(status["error"]["code"], "internal")
        self.assertNotIn("secret", status["error"]["message"])

    def test_the_same_key_finds_the_analysis_job(self):
        data = eight_channel_wav()
        first, _ = self.store.create(analyze_request(data))
        again, created = self.store.create(analyze_request(data))
        self.assertEqual((again["job"], created), (first["job"], False))
        self.assertEqual(again["kind"], "analyze")
        self.assertApiError(409, "wrong_state", self.store.create, analyze_request(data, None))

    def test_a_server_without_analyzer_refuses_analysis(self):
        store = self.make_store()
        self.assertApiError(400, "bad_request", store.create, analyze_request(eight_channel_wav()))


class AnalyzeHttpTest(unittest.TestCase):
    def setUp(self):
        self.harness = Harness(self, analyzer=FakeAnalyzer())

    def test_the_analysis_endpoint_serves_the_json(self):
        data = eight_channel_wav()
        digest = sha256(data)
        status, _, body = self.harness.request(
            "POST", "/v1/jobs",
            {"Content-Type": "application/json", "Idempotency-Key": f"{digest}:analyze"},
            json.dumps(analyze_body(data)).encode())
        self.assertEqual(status, 201, body)
        job = json.loads(body)["job"]
        self.harness.upload(job, data)
        self.assertEqual(self.harness.request("POST", f"/v1/jobs/{job}/start")[0], 202)
        wait_until(lambda: json.loads(self.harness.request("GET", f"/v1/jobs/{job}")[2])
                   ["state"] == "done")
        status, headers, body = self.harness.request("GET", f"/v1/jobs/{job}/analysis")
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["etag"], f'"{sha256(body)}"')
        self.assertEqual(json.loads(body), a_result())

    def test_info_speaks_api_1_1_and_lists_the_analyzer(self):
        info = json.loads(self.harness.request("GET", "/v1/info")[2])
        self.assertEqual(info["api"], {"major": 1, "minor": 1})
        self.assertEqual([a["name"] for a in info["analyzers"]], ["a3-analyze"])
        analyzer = info["analyzers"][0]
        self.assertEqual(analyzer["inputs"], ["mix", "stems"])
        self.assertIn("MIT", analyzer["models"][0]["licence"])


if __name__ == "__main__":
    unittest.main()
