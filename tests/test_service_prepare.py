# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The prepare job (API 1.2): one upload, the grid while the separation runs, stems and events
at done. No torch, no Beat This!, no Modal."""
import json
import threading
import unittest

import numpy as np

from stemseparator.analysis.local import Analysis
from stemseparator.service.jobs import ApiError, CreateRequest
from tests.service_support import (
    WAIT_SECONDS, Gate, Harness, HeldSeparator, sha256, wait_until, wav_bytes)
from tests.test_service_analyze import a_result
from tests.test_service_jobs import StoreTestCase


def grid_of(result: dict) -> dict:
    return {**result, "events": [], "curves": None, "complete": False}


def final_of(result: dict) -> dict:
    return {**result, "complete": True}


class PreparingAnalyzer:
    """Grid and events as LocalAnalyzer gives them; the grid can be held at a gate or fail."""

    def __init__(self, result: dict | None = None, hold_grid: bool = False,
                 grid_error: Exception | None = None, events_error: Exception | None = None):
        self.result = a_result() if result is None else result
        self.gate = Gate() if hold_grid else None
        self.grid_error = grid_error
        self.events_error = events_error
        self.grid_calls, self.event_calls = [], []
        self.grid_done = threading.Event()

    def analyze_grid(self, audio, sample_rate, on_stage=lambda text, progress: None):
        try:
            self.grid_calls.append((audio.shape, sample_rate))
            on_stage("beats", 0.1)
            if self.gate is not None:
                self.gate.pass_through()
            if self.grid_error is not None:
                raise self.grid_error
            return Analysis(grid_of(self.result), 2.0, "NVIDIA A10")
        finally:
            self.grid_done.set()

    def add_events(self, grid, stems, stem_names, sample_rate,
                   on_stage=lambda text, progress: None):
        self.event_calls.append((grid, np.asarray(stems).shape, tuple(stem_names), sample_rate,
                                 float(np.max(np.abs(stems)))))
        if self.events_error is not None:
            raise self.events_error
        return Analysis(final_of({**self.result, **{k: grid[k] for k in ("beats", "downbeats")}}),
                        0.5, "NVIDIA A10")


def prepare_body(data: bytes, model_set: str = "space4", fmt: str = "wav") -> dict:
    return {"kind": "prepare", "model_set": model_set, "bytes": len(data),
            "sha256": sha256(data), "format": fmt, "stems": None}


def prepare_request(data: bytes, model_set: str = "space4") -> CreateRequest:
    return CreateRequest.parse(prepare_body(data, model_set),
                               f"{sha256(data)}:prepare:{model_set}")


class PrepareRequestTest(unittest.TestCase):
    def test_a_prepare_body_parses_with_its_own_key(self):
        data = wav_bytes()
        request = prepare_request(data)
        self.assertEqual((request.kind, request.model_set, request.stems, request.key),
                         ("prepare", "space4", None, f"{sha256(data)}:prepare:space4"))
        self.assertEqual(request.channels, (1, 2))

    def test_refusals_are_bad_requests(self):
        data = wav_bytes()
        key = f"{sha256(data)}:prepare:space4"
        cases = {
            "no model set": ({**prepare_body(data), "model_set": None}, key),
            "stems": ({**prepare_body(data), "stems": ["low", "tops", "music", "vocals"]}, key),
            "the key of a separation": (prepare_body(data), f"{sha256(data)}:space4"),
            "the key of an analysis": (prepare_body(data), f"{sha256(data)}:analyze"),
        }
        for name, (body, given) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ApiError) as caught:
                    CreateRequest.parse(body, given)
                self.assertEqual(caught.exception.code, "bad_request")


class PrepareStoreTest(StoreTestCase):
    def setUp(self):
        super().setUp()
        self.separator = HeldSeparator(hold_at=(1,))
        self.analyzer = PreparingAnalyzer(hold_grid=True)
        self.store = self.make_store(analyzer=self.analyzer)

    def started(self, data: bytes | None = None, model_set: str = "space4") -> str:
        data = wav_bytes() if data is None else data
        job, created = self.store.create(prepare_request(data, model_set))
        self.assertTrue(created)
        self.assertEqual(job["kind"], "prepare")
        self.upload_all(job["job"], data)
        self.store.start(job["job"])
        return job["job"]

    def test_the_grid_comes_first_then_stems_and_events_at_done(self):
        self.store.start_worker()
        job = self.started()
        self.assertTrue(self.analyzer.gate.reached.wait(WAIT_SECONDS))
        self.assertTrue(self.separator.gate(1).reached.wait(WAIT_SECONDS))
        running = self.store.status(job)
        self.assertEqual((running["state"], running["partial_analysis"]), ("running", None))
        self.assertApiError(409, "wrong_state", self.store.analysis, job)
        self.analyzer.gate.opened.set()
        wait_until(lambda: self.store.status(job)["partial_analysis"] is not None)
        status = self.store.status(job)
        self.assertEqual(status["state"], "running")
        self.assertIsNone(status["result"])
        text = self.store.analysis(job).read_bytes()
        self.assertEqual(json.loads(text), grid_of(a_result()))
        self.assertEqual(status["partial_analysis"], {"bytes": len(text), "sha256": sha256(text)})
        self.assertApiError(409, "wrong_state", self.store.stem, job, 1)

        self.separator.gate(1).opened.set()
        done = self.run_to_end(job)
        self.assertEqual((done["state"], done["kind"], done["model_set"]),
                         ("done", "prepare", "space4"))
        self.assertIsNone(done["partial_analysis"])
        result = done["result"]
        self.assertEqual(result["stem_names"], ["low", "tops", "music", "vocals"])
        self.assertEqual([f["n"] for f in result["files"]], [1, 2, 3, 4])
        final = self.store.analysis(job).read_bytes()
        self.assertEqual(json.loads(final), final_of(a_result()))
        self.assertEqual(result["analysis"], {"bytes": len(final), "sha256": sha256(final),
                                              "events": 1})
        self.assertEqual(self.store.stem(job, 2).name, "tops")

    def test_the_events_read_the_written_stems_on_the_grid(self):
        self.store.start_worker()
        self.analyzer.gate.opened.set()
        self.separator.gate(1).opened.set()
        job = self.started()
        self.run_to_end(job)
        (grid, shape, names, rate, peak), = self.analyzer.event_calls
        self.assertEqual(grid, grid_of(a_result()))
        self.assertEqual((shape, names, rate), ((4, 441, 2), ("low", "tops", "music", "vocals"),
                                                44100))
        self.assertLessEqual(peak, 1.0)
        self.assertEqual(len(self.separator.calls), 1)
        self.assertEqual(self.analyzer.grid_calls, [((22050, 2), 44100)])

    def test_the_whole_job_is_timed_on_the_store_clock(self):
        self.store.start_worker()
        job = self.started()
        self.assertTrue(self.separator.gate(1).reached.wait(WAIT_SECONDS))
        self.analyzer.gate.opened.set()
        self.clock.advance(540)
        self.separator.gate(1).opened.set()
        self.assertEqual(self.run_to_end(job)["result"]["gpu_seconds"], 540.0)

    def test_progress_is_the_separations_scaled_to_nine_tenths(self):
        self.store.start_worker()
        job = self.started()
        self.assertTrue(self.separator.gate(1).reached.wait(WAIT_SECONDS))
        status = self.store.status(job)
        self.assertEqual(status["stage"], "model 2/3 (mdx23c_drumsep_6stem)")
        self.assertEqual(status["progress"], 0.3)
        self.analyzer.gate.opened.set()
        self.separator.gate(1).opened.set()

    def test_a_failing_beat_tracker_fails_the_job_at_once(self):
        OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        self.analyzer.grid_error = OutOfMemoryError("CUDA /secret")
        self.store.start_worker()
        job = self.started()
        self.assertTrue(self.separator.gate(1).reached.wait(WAIT_SECONDS))
        self.analyzer.gate.opened.set()
        wait_until(lambda: self.store.status(job)["state"] == "failed")
        status = self.store.status(job)
        self.assertEqual(status["error"]["code"], "gpu_out_of_memory")
        self.assertIsNone(status["partial_analysis"])
        self.separator.gate(1).opened.set()
        self.assertTrue(self.separator.finished.wait(WAIT_SECONDS))
        wait_until(self.store.idle)
        self.assertEqual(self.store.status(job)["error"]["code"], "gpu_out_of_memory")
        self.assertEqual(self.analyzer.event_calls, [])
        self.assertApiError(409, "wrong_state", self.store.analysis, job)

    def test_a_failing_separation_fails_the_job_and_keeps_no_analysis(self):
        from stemseparator.separator import SeparatorError
        self.separator.fail_at, self.separator.error = 1, SeparatorError("no", transient=False)
        self.analyzer.gate.opened.set()
        self.store.start_worker()
        job = self.started()
        wait_until(lambda: self.analyzer.grid_done.is_set())
        self.separator.gate(1).opened.set()
        status = self.run_to_end(job)
        self.assertEqual(status["error"]["code"], "separation_failed")
        self.assertIsNone(status["partial_analysis"])
        self.assertApiError(409, "wrong_state", self.store.analysis, job)
        self.assertEqual(self.analyzer.event_calls, [])

    def test_failing_events_are_an_internal_job_error(self):
        self.analyzer.events_error = RuntimeError("boom /secret")
        self.analyzer.gate.opened.set()
        self.separator.gate(1).opened.set()
        self.store.start_worker()
        status = self.run_to_end(self.started())
        self.assertEqual(status["error"]["code"], "internal")
        self.assertNotIn("secret", status["error"]["message"])

    def test_a_final_document_that_breaks_the_contract_is_broken_output(self):
        self.analyzer.result = {**a_result(), "schema": 2}
        self.analyzer.gate.opened.set()
        self.separator.gate(1).opened.set()
        self.store.start_worker()
        status = self.run_to_end(self.started())
        self.assertEqual(status["error"]["code"], "broken_output")

    def test_cancel_while_the_separation_runs(self):
        self.store.start_worker()
        job = self.started()
        self.assertTrue(self.separator.gate(1).reached.wait(WAIT_SECONDS))
        self.analyzer.gate.opened.set()
        wait_until(lambda: self.store.status(job)["partial_analysis"] is not None)
        self.store.delete(job)
        self.assertEqual(self.store.status(job)["state"], "cancelled")
        self.separator.gate(1).opened.set()
        wait_until(self.store.idle)
        self.assertApiError(404, "unknown_job", self.store.status, job)
        self.assertEqual(self.analyzer.event_calls, [])

    def test_the_same_key_finds_the_job_and_differs_from_a_separation(self):
        data = wav_bytes()
        first, _ = self.store.create(prepare_request(data))
        again, created = self.store.create(prepare_request(data))
        self.assertEqual((again["job"], created), (first["job"], False))
        separation, created = self.store.create(CreateRequest.parse(
            {"model_set": "space4", "bytes": len(data), "sha256": sha256(data), "format": "wav"},
            f"{sha256(data)}:space4"))
        self.assertTrue(created)
        self.assertNotEqual(separation["job"], first["job"])

    def test_unknown_model_set_and_no_analyzer_are_refused(self):
        self.assertApiError(422, "unknown_model_set", self.store.create,
                            prepare_request(wav_bytes(), "space5"))
        self.assertApiError(400, "bad_request", self.make_store().create,
                            prepare_request(wav_bytes()))

    def test_other_kinds_never_carry_a_partial_analysis(self):
        self.store.start_worker()
        self.separator.gate(1).opened.set()
        job, queued = self.queued_job()
        self.assertIsNone(queued["partial_analysis"])
        self.assertIsNone(self.run_to_end(job)["partial_analysis"])


class PrepareHttpTest(unittest.TestCase):
    def test_one_upload_and_the_grid_over_http_before_done(self):
        separator = HeldSeparator(hold_at=(2,))
        harness = Harness(self, separator=separator, analyzer=PreparingAnalyzer())
        data = wav_bytes()
        status, _, body = harness.request(
            "POST", "/v1/jobs",
            {"Content-Type": "application/json",
             "Idempotency-Key": f"{sha256(data)}:prepare:space4"},
            json.dumps(prepare_body(data)).encode())
        self.assertEqual(status, 201, body)
        job = json.loads(body)["job"]
        harness.upload(job, data)
        self.assertEqual(harness.request("POST", f"/v1/jobs/{job}/start")[0], 202)
        self.assertTrue(separator.gate(2).reached.wait(WAIT_SECONDS))
        wait_until(lambda: json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])
                   ["partial_analysis"] is not None)
        status, headers, body = harness.request("GET", f"/v1/jobs/{job}/analysis")
        self.assertEqual((status, headers["etag"]), (200, f'"{sha256(body)}"'))
        self.assertIs(json.loads(body)["complete"], False)
        separator.gate(2).opened.set()
        wait_until(lambda: json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])
                   ["state"] == "done")
        self.assertIs(json.loads(harness.request("GET", f"/v1/jobs/{job}/analysis")[2])
                      ["complete"], True)
        self.assertEqual(harness.request("GET", f"/v1/jobs/{job}/stems/1")[0], 200)

    def test_info_speaks_api_1_2(self):
        harness = Harness(self, analyzer=PreparingAnalyzer())
        info = json.loads(harness.request("GET", "/v1/info")[2])
        self.assertEqual(info["api"], {"major": 1, "minor": 2})


if __name__ == "__main__":
    unittest.main()
