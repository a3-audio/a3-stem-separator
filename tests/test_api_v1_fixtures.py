# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The API v1 document and its JSON fixtures say the same thing, and use the code's names.

The fixtures in service/api-v1/examples/ are shared test data for the server (Python) and the
client (C++, a3-tunes); this test keeps them honest against service/api-v1.md and the registry.
"""
import json
import re
import unittest
from pathlib import Path

from stemseparator import cost, pipeline
from stemseparator.remote.registry import DEFAULT_MODEL_SET, MODEL_SETS, MODELS, MSST_COMMIT

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "service" / "api-v1.md"
EXAMPLES = ROOT / "service" / "api-v1" / "examples"

TOKEN_MARK = "PLACEHOLDER"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
JOB_ID = re.compile(r"^j_[0-9a-f]{32}$")
# transport._STEM_NAME: a name becomes part of a file name.
STEM_NAME = re.compile(r"^[a-z]{1,16}$")
TYPE_WORDS = ("string", "integer", "number", "boolean", "object", "array", "null")


def _reject_constant(name):
    raise ValueError(f"non-standard JSON constant {name}")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def doc_text() -> str:
    return DOC.read_text(encoding="utf-8")


def _table_after(text: str, marker: str) -> list[list[str]]:
    """Body rows of the first markdown table after `<!-- marker -->`, cells stripped."""
    start = text.index(f"<!-- {marker} -->")
    rows, in_table = [], False
    for line in text[start:].splitlines()[1:]:
        if line.startswith("|"):
            in_table = True
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
        elif in_table:
            break
    return [row for row in rows[2:]]  # header and separator rows dropped


def _code(cell: str) -> str:
    match = re.fullmatch(r"`([^`]+)`", cell)
    if not match:
        raise AssertionError(f"expected one `code` cell, got {cell!r}")
    return match.group(1)


def doc_shapes() -> dict[str, dict[str, set[str]]]:
    """shape name -> field path -> allowed JSON types."""
    text = doc_text()
    shapes = {}
    for name in re.findall(r"<!-- shape: (\w+) -->", text):
        fields = {}
        for row in _table_after(text, f"shape: {name}"):
            # "array of string or null" -> {array, null}: the first word of each alternative.
            types = {alternative.split()[0] for alternative in row[1].split(" or ")}
            assert types <= set(TYPE_WORDS), f"unknown type in {row!r}"
            fields[_code(row[0])] = types
        shapes[name] = fields
    return shapes


def doc_free_form() -> set[tuple[str, str]]:
    """(shape, field) whose content the document leaves open ("free-form"): not checked below."""
    text = doc_text()
    return {(name, _code(row[0]))
            for name in re.findall(r"<!-- shape: (\w+) -->", text)
            for row in _table_after(text, f"shape: {name}") if row[2].startswith("free-form")}


def doc_codes(kind: str) -> dict[str, tuple[int | None, str]]:
    """code -> (HTTP status or None, transient as written: yes/no/either)."""
    codes = {}
    for row in _table_after(doc_text(), f"codes: {kind}"):
        if kind == "http":
            codes[_code(row[1])] = (int(row[0]), row[2])
        else:
            codes[_code(row[0])] = (None, row[1])
    return codes


def doc_endpoints() -> list[tuple[str, re.Pattern]]:
    endpoints = []
    for row in _table_after(doc_text(), "endpoints"):
        method, path = _code(row[0]).split(" ", 1)
        pattern = re.escape(path).replace(r"\{job\}", r"[^/]+").replace(r"\{n\}", r"[^/]+")
        endpoints.append((method, re.compile(f"^{pattern}$")))
    return endpoints


def doc_version() -> tuple[int, int]:
    match = re.search(r"API version: \*\*(\d+)\.(\d+)\*\*", doc_text())
    return int(match.group(1)), int(match.group(2))


def doc_states() -> list[str]:
    line = doc_text().split("<!-- states -->", 1)[1].strip().splitlines()[0]
    return re.findall(r"`([a-z_]+)`", line)


def fixture_files() -> list[Path]:
    return sorted(EXAMPLES.glob("*.json"))


def exchanges() -> list[tuple[str, dict]]:
    """Every request/response pair of every fixture, labelled for messages."""
    pairs = []
    for path in fixture_files():
        data = load_json(path)
        if "exchanges" in data:
            pairs += [(f"{path.name}#{i}", item) for i, item in enumerate(data["exchanges"])]
        else:
            pairs.append((path.name, data))
    return pairs


def _paths(value, prefix: str, out: dict[str, list]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            out.setdefault(path, []).append(item)
            _paths(item, path, out)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (dict, list)):
                _paths(item, f"{prefix}[]", out)


def _type_of(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    return {str: "string", dict: "object", list: "array"}[type(value)]


def _type_allowed(value, allowed: set[str]) -> bool:
    kind = _type_of(value)
    return kind in allowed or (kind == "integer" and "number" in allowed)


def _parent(path: str) -> str:
    return path.rsplit(".", 1)[0] if "." in path else ""


class ShapeChecker:
    def __init__(self, test: unittest.TestCase, shapes, free_form=frozenset()):
        self.test = test
        self.shapes = shapes
        self.free_form = free_form

    def check(self, label: str, shape: str, body) -> None:
        self.test.assertIn(shape, self.shapes, f"{label}: shape {shape} not in the document")
        fields = self.shapes[shape]
        found: dict[str, list] = {}
        _paths(body, "", found)
        open_fields = [field for name, field in self.free_form if name == shape]
        found = {path: values for path, values in found.items()
                 if not any(path.startswith(f"{field}.") for field in open_fields)}
        self._open = set(open_fields)
        extra = set(found) - set(fields)
        self.test.assertEqual(extra, set(), f"{label}: fields the document does not name")
        for path, values in found.items():
            for value in values:
                self.test.assertTrue(_type_allowed(value, fields[path]),
                                     f"{label}: {path}={value!r} is not {fields[path]}")
        self._check_complete(label, body, "", fields)

    def _check_complete(self, label, value, prefix, fields) -> None:
        if isinstance(value, list):
            for item in value:
                self._check_complete(label, item, f"{prefix}[]", fields)
            return
        if not isinstance(value, dict):
            return
        if prefix in self._open:
            return
        expected = {p.rsplit(".", 1)[-1] for p in fields if _parent(p) == prefix}
        self.test.assertEqual(set(value), expected, f"{label}: fields of {prefix or 'body'}")
        for key, item in value.items():
            self._check_complete(label, item, f"{prefix}.{key}" if prefix else key, fields)


class FixturesParseTest(unittest.TestCase):
    def test_fixtures_exist_and_parse_as_strict_json(self):
        files = fixture_files()
        self.assertGreater(len(files), 10)
        for path in files:
            with self.subTest(path.name):
                self.assertIsInstance(load_json(path), dict)

    def test_every_exchange_has_request_and_response(self):
        for label, pair in exchanges():
            with self.subTest(label):
                self.assertIn(pair["request"]["method"], ("GET", "HEAD", "POST", "PUT", "DELETE"))
                self.assertTrue(pair["request"]["path"].startswith("/"))
                status = pair["response"]["status"]
                # null: the connection broke and no response came (the transcript says why).
                self.assertTrue(isinstance(status, int) or "note" in pair["response"], label)
                for side in (pair["request"], pair["response"]):
                    self.assertFalse("json" in side and "binary" in side, label)


class ShapesTest(unittest.TestCase):
    def setUp(self):
        self.checker = ShapeChecker(self, doc_shapes(), doc_free_form())

    def test_document_names_the_shapes(self):
        self.assertEqual(set(doc_shapes()), {"health", "info", "create_job_request", "job",
                                             "status", "error", "analysis"})

    def test_only_evidence_is_free_form(self):
        self.assertEqual(doc_free_form(), {("analysis", "events[].evidence")})

    def test_every_json_body_has_exactly_the_documented_fields(self):
        for label, pair in exchanges():
            for side_name in ("request", "response"):
                side = pair[side_name]
                with self.subTest(f"{label} {side_name}"):
                    if "json" in side:
                        self.checker.check(label, side["shape"], side["json"])
                    else:
                        self.assertNotIn("shape", side)

    def test_json_responses_carry_the_json_content_type(self):
        for label, pair in exchanges():
            response = pair["response"]
            if "json" in response:
                self.assertEqual(response["headers"]["Content-Type"],
                                 "application/json; charset=utf-8", label)

    def test_states_are_the_documented_states(self):
        states = set(doc_states())
        self.assertEqual(states, {"uploading", "queued", "running", "done", "failed", "cancelled"})
        for label, pair in exchanges():
            body = pair["response"].get("json", {})
            if pair["response"].get("shape") in ("job", "status"):
                self.assertIn(body["state"], states, label)


class ErrorCodesTest(unittest.TestCase):
    def error_fixtures(self):
        for label, pair in exchanges():
            if pair["response"].get("shape") == "error":
                yield label, pair["response"]

    def job_errors(self):
        for label, pair in exchanges():
            if pair["response"].get("shape") == "status" and pair["response"]["json"]["error"]:
                yield label, pair["response"]["json"]

    @staticmethod
    def _transient_matches(written: str, value: bool) -> bool:
        return written == "either" or (written == "yes") == value

    def test_http_error_codes_in_doc_equal_those_in_fixtures(self):
        documented = doc_codes("http")
        seen = {response["json"]["error"]["code"] for _, response in self.error_fixtures()}
        self.assertEqual(seen, set(documented))
        for name in documented:
            self.assertTrue((EXAMPLES / f"error-{name}.json").exists(), name)

    def test_http_error_status_and_transient_match_the_doc(self):
        documented = doc_codes("http")
        for label, response in self.error_fixtures():
            error = response["json"]["error"]
            status, transient = documented[error["code"]]
            self.assertEqual(response["status"], status, label)
            self.assertTrue(self._transient_matches(transient, error["transient"]), label)

    def test_job_error_codes_in_doc_equal_those_in_fixtures(self):
        documented = doc_codes("job")
        seen = {body["error"]["code"] for _, body in self.job_errors()}
        self.assertEqual(seen, set(documented))
        for label, body in self.job_errors():
            _, transient = documented[body["error"]["code"]]
            self.assertTrue(self._transient_matches(transient, body["error"]["transient"]), label)
            expected_state = "cancelled" if body["error"]["code"] == "cancelled" else "failed"
            self.assertEqual(body["state"], expected_state, label)

    def test_only_terminal_failures_carry_an_error(self):
        for label, pair in exchanges():
            if pair["response"].get("shape") != "status":
                continue
            body = pair["response"]["json"]
            self.assertEqual(body["error"] is not None, body["state"] in ("failed", "cancelled"),
                             label)
            self.assertEqual(body["result"] is not None, body["state"] == "done", label)

    def test_retry_after_on_busy_and_warming_up(self):
        for label, response in self.error_fixtures():
            if response["json"]["error"]["code"] in ("busy", "warming_up"):
                self.assertRegex(response["headers"]["Retry-After"], r"^\d+$", label)

    def test_unauthorized_names_the_scheme(self):
        response = load_json(EXAMPLES / "error-unauthorized.json")["response"]
        self.assertEqual(response["headers"]["WWW-Authenticate"], 'Bearer realm="a3sep"')


class EndpointsTest(unittest.TestCase):
    def test_every_request_hits_a_documented_endpoint(self):
        endpoints = doc_endpoints()
        for label, pair in exchanges():
            error = pair["response"].get("json", {}).get("error")
            if error and error.get("code") in ("not_found", "method_not_allowed"):
                continue
            request = pair["request"]
            matches = [p for m, p in endpoints if m == request["method"] and p.match(request["path"])]
            self.assertTrue(matches, f"{label}: {request['method']} {request['path']}")

    def test_every_documented_endpoint_appears_in_a_transcript(self):
        transcript = [exchange for path in sorted(EXAMPLES.glob("transcript*.json"))
                      for exchange in load_json(path)["exchanges"]]
        for method, pattern in doc_endpoints():
            hits = [x for x in transcript
                    if x["request"]["method"] == method and pattern.match(x["request"]["path"])]
            self.assertTrue(hits, f"{method} {pattern.pattern} not in the transcript")

    def test_auth_on_everything_but_health_and_only_placeholder_tokens(self):
        for label, pair in exchanges():
            request = pair["request"]
            header = request.get("headers", {}).get("Authorization")
            if request["path"] == "/v1/health":
                self.assertIsNone(header, label)
                continue
            self.assertIsNotNone(header, label)
            self.assertTrue(header.startswith("Bearer ") and TOKEN_MARK in header, label)

    def test_no_secret_shaped_text_besides_placeholders(self):
        for path in fixture_files():
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r'"Authorization": "([^"]*)"', text):
                self.assertIn(TOKEN_MARK, match.group(1), path.name)
            self.assertNotIn("MODAL_TOKEN", text, path.name)


class VersionTest(unittest.TestCase):
    def test_versions_agree(self):
        major, minor = doc_version()
        info = load_json(EXAMPLES / "info.json")["response"]["json"]
        self.assertEqual((info["api"]["major"], info["api"]["minor"]), (major, minor))
        for path in sorted(EXAMPLES.glob("transcript*.json")):
            self.assertEqual(load_json(path)["api"], {"major": major, "minor": minor}, path.name)
        for label, pair in exchanges():
            body = pair["response"].get("json", {})
            if pair["response"].get("shape") == "info":
                self.assertEqual(body["api"], {"major": major, "minor": minor}, label)
            self.assertTrue(pair["request"]["path"].startswith(f"/v{major}/"), label)


class InfoMatchesCodeTest(unittest.TestCase):
    def setUp(self):
        self.info = load_json(EXAMPLES / "info.json")["response"]["json"]

    def test_model_sets_are_the_registry(self):
        sets = self.info["model_sets"]
        self.assertEqual([s["name"] for s in sets], list(MODEL_SETS))
        for item in sets:
            with self.subTest(item["name"]):
                code = MODEL_SETS[item["name"]]
                self.assertEqual(item["default"], item["name"] == DEFAULT_MODEL_SET)
                self.assertEqual(tuple(item["stems"]), code.stem_names)
                self.assertEqual(item["checkpoint_runs"], cost.checkpoint_runs(item["name"]))
                self.assertEqual([m["name"] for m in item["models"]], list(code.models))
                for model in item["models"]:
                    self.assertEqual(model["licence"], MODELS[model["name"]].licence)

    def test_limits_and_hints_are_the_code(self):
        limits = self.info["limits"]
        self.assertEqual(limits["max_seconds"], pipeline.MAX_SECONDS)
        self.assertEqual(limits["output_sample_rate"], pipeline.OUTPUT_SAMPLE_RATE)
        self.assertEqual(self.info["cost_hint"]["gpu_seconds_per_audio_second_per_run"],
                         cost.GPU_SECONDS_PER_AUDIO_SECOND)
        self.assertEqual(self.info["image"]["msst_commit"], MSST_COMMIT)
        self.assertLessEqual(limits["chunk_bytes"], limits["max_upload_bytes"])


class TranscriptTest(unittest.TestCase):
    def setUp(self):
        self.steps = load_json(EXAMPLES / "transcript.json")["exchanges"]
        self.info = next(x["response"]["json"] for x in self.steps
                         if x["request"]["path"] == "/v1/info")
        self.create = next(x for x in self.steps if x["request"]["path"] == "/v1/jobs")

    def test_one_job_id_throughout(self):
        job = self.create["response"]["json"]["job"]
        self.assertRegex(job, JOB_ID)
        for step in self.steps:
            path = step["request"]["path"]
            if path.startswith("/v1/jobs/"):
                self.assertEqual(path.split("/")[3], job, path)

    def test_idempotency_key_is_sha256_and_model_set(self):
        for step in self.steps:
            if step["request"]["path"] != "/v1/jobs":
                continue
            body = step["request"]["json"]
            self.assertRegex(body["sha256"], HEX64)
            self.assertIn(body["model_set"], MODEL_SETS)
            self.assertEqual(step["request"]["headers"]["Idempotency-Key"],
                             f"{body['sha256']}:{body['model_set']}")
        statuses = [s["response"]["status"] for s in self.steps
                    if s["request"]["path"] == "/v1/jobs"]
        self.assertEqual(statuses, [201, 200])

    def test_chunks_are_contiguous_and_upload_offset_follows(self):
        total = self.create["request"]["json"]["bytes"]
        offset = 0
        for step in self.steps:
            request, response = step["request"], step["response"]
            if not request["path"].endswith("/upload"):
                continue
            if request["method"] == "HEAD":
                self.assertEqual(int(response["headers"]["Upload-Offset"]), offset)
                continue
            first, last, size = map(int, re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", request["headers"]["Content-Range"]).groups())
            self.assertEqual(size, total)
            self.assertEqual(first, offset)
            self.assertEqual(request["binary"]["bytes"], last - first + 1)
            self.assertEqual(int(request["headers"]["Content-Length"]), last - first + 1)
            self.assertLessEqual(last - first + 1, self.info["limits"]["chunk_bytes"])
            if response["status"] is None:  # connection lost: the chunk did not count
                continue
            offset = last + 1
            self.assertEqual(int(response["headers"]["Upload-Offset"]), offset)
        self.assertEqual(offset, total)

    def test_stems_download_whole_and_match_the_result(self):
        done = [s["response"]["json"] for s in self.steps
                if s["response"].get("shape") == "status" and s["response"]["json"]["state"] == "done"]
        result = done[-1]["result"]
        names = MODEL_SETS[done[-1]["model_set"]].stem_names
        self.assertEqual(tuple(result["stem_names"]), names)
        received: dict[int, int] = {}
        for step in self.steps:
            match = re.fullmatch(r"/v1/jobs/[^/]+/stems/(\d)", step["request"]["path"])
            if not match:
                continue
            n = int(match.group(1))
            file = result["files"][n - 1]
            self.assertEqual(file["n"], n)
            self.assertRegex(file["name"], STEM_NAME)
            headers = step["response"]["headers"]
            self.assertEqual(headers["ETag"], f'"{file["sha256"]}"')
            self.assertEqual(headers["Content-Disposition"],
                             f'attachment; filename="{n} - {file["name"]}.flac"')
            first, last, size = map(int, re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", headers["Content-Range"]).groups())
            self.assertEqual(size, file["bytes"])
            self.assertEqual(first, received.get(n, 0))
            self.assertEqual(step["response"]["binary"]["bytes"], last - first + 1)
            received[n] = last + 1
        self.assertEqual(received, {f["n"]: f["bytes"] for f in result["files"]})

    def test_transcript_ends_with_delete(self):
        last = self.steps[-1]
        self.assertEqual(last["request"]["method"], "DELETE")
        self.assertEqual(last["response"]["status"], 204)


class PrepareTranscriptTest(unittest.TestCase):
    """transcript-prepare.json (1.2): one upload, the grid before the stems, everything at done."""

    def setUp(self):
        self.steps = load_json(EXAMPLES / "transcript-prepare.json")["exchanges"]

    def statuses(self) -> list[dict]:
        return [s["response"]["json"] for s in self.steps
                if s["response"].get("shape") == "status"]

    def analyses(self) -> list[tuple[dict, dict]]:
        return [(s["response"]["headers"], s["response"]["json"]) for s in self.steps
                if s["response"].get("shape") == "analysis"]

    def test_one_upload_of_the_original_under_a_prepare_key(self):
        creates = [s for s in self.steps if s["request"]["path"] == "/v1/jobs"]
        self.assertEqual(len(creates), 1)
        body = creates[0]["request"]["json"]
        self.assertEqual((body["kind"], body["stems"]), ("prepare", None))
        self.assertIn(body["model_set"], MODEL_SETS)
        self.assertEqual(creates[0]["request"]["headers"]["Idempotency-Key"],
                         f"{body['sha256']}:prepare:{body['model_set']}")
        uploads = [s for s in self.steps if s["request"]["method"] == "PUT"]
        self.assertEqual(sum(s["request"]["binary"]["bytes"] for s in uploads), body["bytes"])

    def test_the_grid_comes_while_running_and_the_events_at_done(self):
        partial = [s for s in self.statuses() if s["partial_analysis"] is not None]
        self.assertTrue(partial)
        self.assertTrue(all(s["state"] == "running" and s["result"] is None for s in partial))
        (grid_headers, grid), (final_headers, final) = self.analyses()
        self.assertEqual((grid["complete"], grid["events"]), (False, []))
        self.assertTrue(final["complete"])
        self.assertTrue(final["events"])
        same = ("tempo", "beats", "downbeats", "cues", "warnings")
        self.assertEqual({k: grid[k] for k in same}, {k: final[k] for k in same})
        self.assertEqual(grid_headers["ETag"], f'"{partial[0]["partial_analysis"]["sha256"]}"')
        done = self.statuses()[-1]
        self.assertEqual(done["state"], "done")
        self.assertIsNone(done["partial_analysis"])
        self.assertEqual(final_headers["ETag"], f'"{done["result"]["analysis"]["sha256"]}"')
        self.assertEqual(done["result"]["analysis"]["events"], len(final["events"]))

    def test_the_analysis_bodies_hash_to_their_etags(self):
        import hashlib
        for headers, body in self.analyses():
            text = json.dumps(body, allow_nan=False).encode()
            self.assertEqual(headers["ETag"], f'"{hashlib.sha256(text).hexdigest()}"')

    def test_only_prepare_statuses_carry_a_partial_analysis(self):
        for label, pair in exchanges():
            if pair["response"].get("shape") == "status":
                body = pair["response"]["json"]
                if body["partial_analysis"] is not None:
                    self.assertEqual((body["kind"], body["state"]), ("prepare", "running"), label)


if __name__ == "__main__":
    unittest.main()
