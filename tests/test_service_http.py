# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The HTTP layer over a real socket: auth, routing, chunks, ranges, limits, logs."""
import json
import logging
import socket
import subprocess
import sys
import threading
import unittest
from unittest import mock

import soundfile as sf

from stemseparator.service import http as service_http
from stemseparator.service.jobs import Limits, remove_stale_roots
from tests.service_support import (
    TOKEN, Harness, HeldSeparator, noise_stems, sha256, wait_until, wav_bytes)

JSON = {"Content-Type": "application/json"}


def error_of(response) -> dict:
    return json.loads(response[2])["error"]


def create_body(data: bytes, model_set="space4", fmt="wav") -> tuple[dict, bytes]:
    digest = sha256(data)
    headers = {**JSON, "Idempotency-Key": f"{digest}:{model_set}"}
    return headers, json.dumps({"model_set": model_set, "bytes": len(data), "sha256": digest,
                                "format": fmt}).encode()


class AuthTest(unittest.TestCase):
    def setUp(self):
        self.harness = Harness(self)

    def test_health_needs_no_token(self):
        status, headers, body = self.harness.request("GET", "/v1/health", auth=False)
        self.assertEqual((status, json.loads(body)), (200, {"ok": True}))

    def test_missing_wrong_or_other_scheme_is_unauthorized(self):
        for header in (None, "Bearer wrong", f"Basic {TOKEN}", f"Bearer {TOKEN}x", "Bearer",
                       f"Bearer  {TOKEN}", TOKEN):
            with self.subTest(header=header):
                headers = {} if header is None else {"Authorization": header}
                response = self.harness.request("GET", "/v1/info", headers, auth=False)
                self.assertEqual(response[0], 401)
                self.assertEqual(response[1]["www-authenticate"], 'Bearer realm="a3sep"')
                self.assertEqual(error_of(response), {"code": "unauthorized",
                                                      "message": "missing or wrong token",
                                                      "transient": False})

    def test_the_scheme_is_case_insensitive(self):
        response = self.harness.request("GET", "/v1/info", {"Authorization": f"bEaReR {TOKEN}"},
                                        auth=False)
        self.assertEqual(response[0], 200)

    def test_auth_comes_before_everything_under_v1(self):
        for method, path in (("GET", "/v1/jobs/j_" + "0" * 32), ("GET", "/v1/nothing"),
                             ("PUT", "/v1/info"), ("POST", "/v1/jobs")):
            with self.subTest(path=path):
                self.assertEqual(self.harness.request(method, path, auth=False)[0], 401)

    def test_outside_v1_is_not_found_without_auth(self):
        for path in ("/", "/v2/info", "/v1", "/health"):
            with self.subTest(path=path):
                response = self.harness.request("GET", path, auth=False)
                self.assertEqual((response[0], error_of(response)["code"]), (404, "not_found"))

    def test_the_comparison_is_constant_time(self):
        with mock.patch.object(service_http.hmac, "compare_digest",
                               wraps=service_http.hmac.compare_digest) as compare:
            self.harness.request("GET", "/v1/info")
            self.harness.request("GET", "/v1/info", {"Authorization": "Basic x"}, auth=False)
        self.assertEqual(compare.call_count, 2)

    def test_without_a_token_configured_no_header_is_needed(self):
        harness = Harness(self, token=None)
        self.assertEqual(harness.request("GET", "/v1/info", auth=False)[0], 200)


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.harness = Harness(self)

    def test_listed_paths_with_other_methods_name_the_allowed_ones(self):
        job = "j_" + "0" * 32
        cases = [("POST", "/v1/info", "GET"), ("DELETE", "/v1/jobs", "POST"),
                 ("PUT", f"/v1/jobs/{job}", "GET, DELETE"),
                 ("GET", f"/v1/jobs/{job}/upload", "PUT, HEAD"),
                 ("GET", f"/v1/jobs/{job}/start", "POST"),
                 ("DELETE", f"/v1/jobs/{job}/stems/1", "GET"), ("PATCH", "/v1/info", "GET"),
                 ("POST", "/v1/health", "GET")]
        for method, path, allowed in cases:
            with self.subTest(method=method, path=path):
                response = self.harness.request(method, path)
                self.assertEqual((response[0], response[1]["allow"]), (405, allowed))
                self.assertEqual(error_of(response)["code"], "method_not_allowed")

    def test_head_errors_have_no_body(self):
        status, headers, body = self.harness.request("HEAD", "/v1/jobs/j_" + "0" * 32 + "/upload")
        self.assertEqual((status, body), (404, b""))
        status, headers, body = self.harness.request("HEAD", "/v1/info")
        self.assertEqual((status, headers["allow"], body), (405, "GET", b""))
        status, _, body = self.harness.request("HEAD", "/v1/jobs/x/upload", auth=False)
        self.assertEqual((status, body), (401, b""))

    def test_path_traversal_and_odd_ids_are_not_found(self):
        paths = ["/v1/jobs/../../etc/passwd", "/v1/jobs/..%2F..%2Fetc%2Fpasswd/stems/1",
                 "/v1/jobs/%2e%2e/stems/1", "/v1/jobs/j_1/stems/../../../../etc/passwd",
                 "/v1/jobs/j_1/stems/1/../2", "/v1/jobs/j_1/stems/01", "/v1/jobs/j_1/stems/0",
                 "/v1/jobs/j_1/stems/5", "/v1/jobs/" + "a" * 65, "/v1/jobs/j_1/upload/x",
                 "/v1//jobs", "/v1/jobs/", "/v1/info/"]
        for path in paths:
            with self.subTest(path=path):
                response = self.harness.request("GET", path)
                self.assertEqual((response[0], error_of(response)["code"]), (404, "not_found"))
                self.assertNotIn(b"root:", response[2])

    def test_a_query_string_is_ignored(self):
        self.assertEqual(self.harness.request("GET", "/v1/info?x=../../etc")[0], 200)

    def test_unknown_job_id_of_the_right_form(self):
        response = self.harness.request("GET", "/v1/jobs/j_unknown")
        self.assertEqual((response[0], error_of(response)["code"]), (404, "unknown_job"))
        self.assertEqual(self.harness.request("DELETE", "/v1/jobs/j_unknown")[0], 204)

    def test_json_responses_carry_the_content_type(self):
        _, headers, _ = self.harness.request("GET", "/v1/info")
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")


class RequestBodyTest(unittest.TestCase):
    def setUp(self):
        self.harness = Harness(self)

    def test_wrong_content_type_is_bad_request(self):
        headers, body = create_body(wav_bytes())
        headers["Content-Type"] = "text/plain"
        response = self.harness.request("POST", "/v1/jobs", headers, body)
        self.assertEqual((response[0], error_of(response)["code"]), (400, "bad_request"))

    def test_json_with_nan_or_not_an_object_is_bad_request(self):
        for body in (b'{"bytes": NaN}', b"[1]", b"\xff\xfe", b""):
            with self.subTest(body=body):
                response = self.harness.request("POST", "/v1/jobs", {**JSON,
                                                "Idempotency-Key": "x"}, body)
                self.assertEqual((response[0], error_of(response)["code"]), (400, "bad_request"))

    def test_a_json_body_above_64_kib_is_too_large_and_the_connection_stays_usable(self):
        body = b'{"pad": "' + b"x" * 70000 + b'"}'
        response = self.harness.request("POST", "/v1/jobs", JSON, body)
        self.assertEqual((response[0], error_of(response)["code"]), (413, "too_large"))
        self.assertEqual(error_of(response)["message"],
                         "the request body is larger than 65536 bytes")

    def test_a_huge_announced_body_is_refused_unread(self):
        reply = self.harness.raw(
            b"POST /v1/jobs HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + TOKEN.encode()
            + b"\r\nContent-Type: application/json\r\nContent-Length: 1000000000\r\n\r\n{")
        self.assertTrue(reply.startswith(b"HTTP/1.1 413"), reply[:80])
        self.assertIn(b"Connection: close", reply)

    def test_chunked_request_bodies_are_bad_requests(self):
        reply = self.harness.raw(
            b"POST /v1/jobs HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + TOKEN.encode()
            + b"\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            b"2\r\n{}\r\n0\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 400"), reply[:80])

    def test_a_bad_content_length_is_a_bad_request(self):
        reply = self.harness.raw(
            b"POST /v1/jobs HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + TOKEN.encode()
            + b"\r\nContent-Type: application/json\r\nContent-Length: -5\r\n\r\n")
        self.assertTrue(reply.startswith(b"HTTP/1.1 400"), reply[:80])

    def test_two_requests_on_one_connection_after_an_error(self):
        import http.client
        connection = http.client.HTTPConnection("127.0.0.1", self.harness.port, timeout=10)
        self.addCleanup(connection.close)
        auth = {"Authorization": f"Bearer {TOKEN}"}
        connection.request("POST", "/v1/jobs", b"{bad", {**auth, **JSON})
        response = connection.getresponse()
        response.read()
        self.assertEqual(response.status, 400)
        connection.request("GET", "/v1/info", headers=auth)
        self.assertEqual(connection.getresponse().status, 200)


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.limits = Limits(chunk_bytes=4096)
        self.harness = Harness(self, limits=self.limits)
        self.data = wav_bytes(0.2)
        self.job = self.harness.create(self.data, fmt="wav")

    def put(self, first, last, body=None, total=None):
        body = self.data[first:last + 1] if body is None else body
        total = len(self.data) if total is None else total
        return self.harness.request("PUT", f"/v1/jobs/{self.job}/upload",
                                    {"Content-Type": "application/octet-stream",
                                     "Content-Range": f"bytes {first}-{last}/{total}"}, body)

    def offset(self):
        status, headers, body = self.harness.request("HEAD", f"/v1/jobs/{self.job}/upload")
        self.assertEqual((status, body), (204, b""))
        return int(headers["upload-offset"])

    def test_resume_after_a_dropped_chunk(self):
        self.assertEqual(self.put(0, 4095)[1]["upload-offset"], "4096")
        head = (f"PUT /v1/jobs/{self.job}/upload HTTP/1.1\r\nHost: x\r\n"
                f"Authorization: Bearer {TOKEN}\r\nContent-Type: application/octet-stream\r\n"
                f"Content-Range: bytes 4096-8191/{len(self.data)}\r\n"
                f"Content-Length: 4096\r\n\r\n").encode()
        self.harness.raw(head + self.data[4096:6000], read_reply=False)
        wait_until(lambda: self.offset() == 4096)
        self.assertEqual(self.put(4096, 8191)[1]["upload-offset"], "8192")

    def test_a_wrong_offset_answers_where_to_continue(self):
        self.put(0, 4095)
        response = self.put(8192, 9000)
        self.assertEqual((response[0], response[1]["upload-offset"]), (409, "4096"))
        self.assertEqual(error_of(response)["code"], "offset_mismatch")
        self.assertEqual(self.put(4096, 8191)[0], 204)

    def test_a_repeated_chunk_is_ignored(self):
        self.put(0, 4095)
        response = self.put(0, 4095, b"z" * 4096)
        self.assertEqual((response[0], response[1]["upload-offset"]), (204, "4096"))

    def test_a_chunk_above_chunk_bytes_is_too_large(self):
        response = self.put(0, 4096)
        self.assertEqual((response[0], error_of(response)["code"]), (413, "too_large"))

    def test_bad_content_range_and_length(self):
        for headers in ({"Content-Range": "bytes 0-9/1"}, {},
                        {"Content-Range": f"bytes 0-10/{len(self.data)}"}):
            with self.subTest(headers=headers):
                response = self.harness.request("PUT", f"/v1/jobs/{self.job}/upload", headers,
                                                self.data[:10])
                self.assertEqual((response[0], error_of(response)["code"]), (400, "bad_request"))

    def test_checksum_mismatch_at_start(self):
        headers, body = create_body(self.data, fmt="wav")
        other = bytearray(self.data)
        other[-1] ^= 0xFF
        job = self.job
        for first in range(0, len(other), 4096):
            piece = bytes(other[first:first + 4096])
            self.harness.request("PUT", f"/v1/jobs/{job}/upload",
                                 {"Content-Range": f"bytes {first}-{first + len(piece) - 1}/"
                                                   f"{len(other)}"}, piece)
        response = self.harness.request("POST", f"/v1/jobs/{job}/start")
        self.assertEqual((response[0], error_of(response)["code"]), (409, "checksum_mismatch"))
        self.assertEqual(self.harness.request("GET", f"/v1/jobs/{job}")[0], 404)

    def test_double_start_answers_the_status_twice(self):
        self.harness.upload(self.job, self.data)
        first = self.harness.request("POST", f"/v1/jobs/{self.job}/start")
        second = self.harness.request("POST", f"/v1/jobs/{self.job}/start")
        self.assertEqual((first[0], second[0]), (202, 202))
        self.assertEqual(json.loads(first[2])["job"], json.loads(second[2])["job"])
        self.harness.wait_idle()
        self.assertEqual(len(self.harness.separator.calls), 1)

    def test_upload_after_start_is_wrong_state(self):
        self.harness.upload(self.job, self.data)
        self.harness.request("POST", f"/v1/jobs/{self.job}/start")
        response = self.put(0, 4095)
        self.assertEqual((response[0], error_of(response)["code"]), (409, "wrong_state"))


class IdempotencyTest(unittest.TestCase):
    def test_same_key_returns_the_job_and_another_body_is_refused(self):
        harness = Harness(self)
        data = wav_bytes()
        headers, body = create_body(data)
        first = harness.request("POST", "/v1/jobs", headers, body)
        again = harness.request("POST", "/v1/jobs", headers, body)
        self.assertEqual((first[0], again[0]), (201, 200))
        self.assertEqual(json.loads(first[2]), json.loads(again[2]))
        job = json.loads(first[2])["job"]
        self.assertEqual(again[1]["location"], f"/v1/jobs/{job}")
        _, other = create_body(data, fmt="flac")
        response = harness.request("POST", "/v1/jobs", headers, other)
        self.assertEqual((response[0], error_of(response)["code"]), (409, "wrong_state"))

    def test_a_missing_key_is_bad_request(self):
        harness = Harness(self)
        _, body = create_body(wav_bytes())
        response = harness.request("POST", "/v1/jobs", JSON, body)
        self.assertEqual((response[0], error_of(response)["code"]), (400, "bad_request"))


class JobLifeTest(unittest.TestCase):
    def test_queue_full_is_busy_with_retry_after(self):
        harness = Harness(self, worker=False, limits=Limits(max_queued_jobs=1))
        harness.started(wav_bytes(0.1), fmt="wav")
        headers, body = create_body(wav_bytes(0.2))
        response = harness.request("POST", "/v1/jobs", headers, body)
        self.assertEqual((response[0], response[1]["retry-after"]), (429, "60"))

    def test_cancel_mid_job(self):
        separator = HeldSeparator(hold_at=(1,))
        harness = Harness(self, separator=separator)
        job = harness.started(wav_bytes(), fmt="wav")
        self.assertTrue(separator.gate(1).reached.wait(10))
        self.assertEqual(harness.request("DELETE", f"/v1/jobs/{job}")[0], 204)
        self.assertEqual(json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])["state"],
                         "cancelled")
        separator.gate(1).opened.set()
        harness.wait_idle()
        self.assertEqual(harness.request("GET", f"/v1/jobs/{job}")[0], 404)
        self.assertEqual(harness.request("DELETE", f"/v1/jobs/{job}")[0], 204)

    def test_job_timeout_through_http(self):
        separator = HeldSeparator(hold_at=(0,))
        harness = Harness(self, separator=separator)
        job = harness.started(wav_bytes(), fmt="wav")
        self.assertTrue(separator.gate(0).reached.wait(10))
        harness.clock.advance(1800)
        status = json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])
        self.assertEqual((status["state"], status["error"]["code"]),
                         ("failed", "separation_timeout"))
        separator.gate(0).opened.set()
        harness.wait_idle()

    def test_concurrent_polls_while_a_job_runs(self):
        separator = HeldSeparator(hold_at=(0,))
        harness = Harness(self, separator=separator)
        job = harness.started(wav_bytes(), fmt="wav")
        self.assertTrue(separator.gate(0).reached.wait(10))
        results, errors = [], []

        def poll():
            try:
                for _ in range(20):
                    status, _, body = harness.request("GET", f"/v1/jobs/{job}")
                    results.append((status, json.loads(body)["state"]))
            except Exception as error:  # noqa: BLE001 - collected for the assertion
                errors.append(error)
        threads = [threading.Thread(target=poll) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        self.assertEqual(errors, [])
        self.assertEqual(set(results), {(200, "running")})
        self.assertEqual(len(results), 160)
        separator.gate(0).opened.set()
        harness.wait_idle()
        self.assertEqual(json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])["state"], "done")

    def test_a_restart_forgets_jobs_and_leaves_no_files(self):
        harness = Harness(self)
        job = harness.started(wav_bytes(), fmt="wav")
        harness.wait_idle()
        data_root = harness.data_root
        harness.stop()
        remove_stale_roots(data_root)
        restarted = Harness(self, data_root=data_root)
        response = restarted.request("GET", f"/v1/jobs/{job}")
        self.assertEqual((response[0], error_of(response)["code"]), (404, "unknown_job"))
        self.assertEqual([p.name for p in data_root.iterdir()], [restarted.store.root.name])
        self.assertEqual(restarted.started(wav_bytes(0.1), fmt="wav")[:2], "j_")


class StemDownloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stems = noise_stems(44100, loud_first=True, peak=0.9)

    def setUp(self):
        self.harness = Harness(self, separator=HeldSeparator(stems=self.stems))
        self.job = self.harness.started(wav_bytes(), fmt="wav")
        self.harness.wait_idle()
        self.status = json.loads(self.harness.request("GET", f"/v1/jobs/{self.job}")[2])
        self.whole = self.get(1)[2]
        self.size = len(self.whole)

    def get(self, n, range_header=None, method="GET"):
        headers = {} if range_header is None else {"Range": range_header}
        return self.harness.request(method, f"/v1/jobs/{self.job}/stems/{n}", headers)

    def test_whole_files_with_their_names_and_hashes(self):
        for item in self.status["result"]["files"]:
            status, headers, body = self.get(item["n"])
            self.assertEqual(status, 200)
            self.assertEqual(headers["content-type"], "audio/flac")
            self.assertEqual(headers["accept-ranges"], "bytes")
            self.assertEqual(headers["etag"], f'"{item["sha256"]}"')
            self.assertEqual(headers["content-disposition"],
                             f'attachment; filename="{item["n"]} - {item["name"]}.flac"')
            self.assertEqual((len(body), sha256(body)), (item["bytes"], item["sha256"]))

    def test_the_stems_are_24bit_flac(self):
        import io
        info = sf.info(io.BytesIO(self.whole))
        self.assertEqual((info.format, info.subtype, info.samplerate, info.channels),
                         ("FLAC", "PCM_24", 44100, 2))

    def test_single_ranges(self):
        size = self.size
        cases = [("bytes=0-99", 0, 99), (f"bytes=100-{size + 1000}", 100, size - 1),
                 ("bytes=200-", 200, size - 1), ("bytes=-50", size - 50, size - 1),
                 (f"bytes=-{size + 10}", 0, size - 1), (f"bytes={size - 1}-{size - 1}",
                                                        size - 1, size - 1)]
        for header, first, last in cases:
            with self.subTest(header=header):
                status, headers, body = self.get(1, header)
                self.assertEqual(status, 206)
                self.assertEqual(headers["content-range"], f"bytes {first}-{last}/{size}")
                self.assertEqual(int(headers["content-length"]), last - first + 1)
                self.assertEqual(body, self.whole[first:last + 1])

    def test_unsatisfiable_ranges(self):
        for header in (f"bytes={self.size}-", f"bytes={self.size + 5}-{self.size + 10}",
                       "bytes=-0"):
            with self.subTest(header=header):
                response = self.get(1, header)
                self.assertEqual((response[0], response[1]["content-range"]),
                                 (416, f"bytes */{self.size}"))
                self.assertEqual(error_of(response)["code"], "range_not_satisfiable")

    def test_other_ranges_are_ignored(self):
        for header in ("bytes=0-1,5-9", "items=0-9", "bytes=9-0", "bytes=x-", "bytes=-",
                       "bytes=0-9 ", "bytes = 0-9"):
            with self.subTest(header=header):
                status, headers, body = self.get(1, header)
                self.assertEqual((status, body), (200, self.whole))
                self.assertNotIn("content-range", headers)

    def test_stems_before_done_are_wrong_state(self):
        separator = HeldSeparator(hold_at=(0,))
        harness = Harness(self, separator=separator)
        job = harness.started(wav_bytes(), fmt="wav")
        response = harness.request("GET", f"/v1/jobs/{job}/stems/1")
        self.assertEqual((response[0], error_of(response)["code"]), (409, "wrong_state"))
        separator.gate(0).opened.set()

    def test_head_on_a_stem_is_not_allowed(self):
        self.assertEqual(self.get(1, method="HEAD")[0], 405)


class LogTest(unittest.TestCase):
    def test_the_token_never_reaches_a_log_line_or_a_response(self):
        separator = HeldSeparator(fail_at=0, error=RuntimeError(f"Bearer {TOKEN}"))
        with self.assertLogs("stemseparator", logging.DEBUG) as logs:
            harness = Harness(self, separator=separator)
            responses = [harness.request("GET", "/v1/info"),
                         harness.request("GET", "/v1/info", {"Authorization": "Bearer wrong"},
                                         auth=False),
                         harness.request("GET", f"/v1/x?token={TOKEN[:5]}")]
            job = harness.started(wav_bytes(), fmt="wav")
            harness.wait_idle()
            responses.append(harness.request("GET", f"/v1/jobs/{job}"))
            with mock.patch.object(harness.store, "status", side_effect=ValueError(TOKEN)):
                responses.append(harness.request("GET", f"/v1/jobs/{job}"))
        text = "\n".join(logs.output)
        self.assertIn("GET /v1/info", text, "requests are logged")
        self.assertNotIn(TOKEN, text)
        for response in responses:
            self.assertNotIn(TOKEN.encode(), response[2])
            self.assertNotIn(TOKEN, json.dumps(response[1]))


class ImportTest(unittest.TestCase):
    def test_the_service_imports_no_torch_and_no_modal(self):
        code = ("import stemseparator.service.http, stemseparator.service.jobs, "
                "stemseparator.service.info, sys; "
                "print('torch' in sys.modules or 'modal' in sys.modules)")
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                   check=True)
        self.assertEqual(completed.stdout.strip(), "False")


class SocketTimeoutTest(unittest.TestCase):
    def test_a_stalled_client_releases_the_upload(self):
        harness = Harness(self, limits=Limits(chunk_bytes=4096))
        with mock.patch.object(service_http.ServiceHandler, "timeout", 0.3):
            data = wav_bytes(0.2)
            job = harness.create(data, fmt="wav")
            sock = socket.create_connection(("127.0.0.1", harness.port), timeout=10)
            self.addCleanup(sock.close)
            sock.sendall((f"PUT /v1/jobs/{job}/upload HTTP/1.1\r\nHost: x\r\n"
                          f"Authorization: Bearer {TOKEN}\r\n"
                          f"Content-Range: bytes 0-4095/{len(data)}\r\n"
                          f"Content-Length: 4096\r\n\r\n").encode() + data[:100])
            harness.upload(job, data)
        self.assertEqual(json.loads(harness.request("GET", f"/v1/jobs/{job}")[2])["upload_offset"],
                         len(data))


if __name__ == "__main__":
    unittest.main()
