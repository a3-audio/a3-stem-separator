# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""HTTP API v1 (service/api-v1.md) on the standard library's ThreadingHTTPServer.

Routing, auth, bodies and ranges live here; everything about jobs is in jobs.py. No log line
carries a header: the token travels in one, and file names never reach this server at all.
"""
import hashlib
import hmac
import json
import logging
import re
import traceback
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import urlsplit

from stemseparator.service.jobs import (
    ApiError, CreateRequest, IncompleteBody, JobStore, Limits, bad_request, drain, not_found,
    unknown_job)

log = logging.getLogger("stemseparator.service")

MAX_JSON_BYTES = 65536
JSON_TYPE = "application/json; charset=utf-8"
REALM = 'Bearer realm="a3sep"'
_COPY_BYTES = 1 << 20
_JOB = r"(?P<job>[A-Za-z0-9_-]{1,64})"
# Path pattern -> method -> handler name; anything else under /v1/ is not_found.
ROUTES = (
    (re.compile(r"^/v1/health$"), {"GET": "health"}),
    (re.compile(r"^/v1/info$"), {"GET": "info"}),
    (re.compile(r"^/v1/jobs$"), {"POST": "create"}),
    (re.compile(rf"^/v1/jobs/{_JOB}$"), {"GET": "status", "DELETE": "delete"}),
    (re.compile(rf"^/v1/jobs/{_JOB}/upload$"), {"PUT": "upload", "HEAD": "upload_offset"}),
    (re.compile(rf"^/v1/jobs/{_JOB}/start$"), {"POST": "start_job"}),
    (re.compile(rf"^/v1/jobs/{_JOB}/stems/(?P<n>[1-4])$"), {"GET": "stem"}),
    (re.compile(rf"^/v1/jobs/{_JOB}/analysis$"), {"GET": "analysis"}),
)
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
UNSATISFIABLE = "unsatisfiable"


@dataclass
class ServiceApp:
    store: JobStore
    info: Callable[[], dict]
    token: str | None  # None only in the explicit no-token mode on 127.0.0.1
    limits: Limits


def parse_range(header: str | None, size: int):
    """(first, last) of a single byte range, UNSATISFIABLE, or None (no range: whole file)."""
    match = _RANGE.fullmatch(header or "")
    if not match or match.group(1) == match.group(2) == "":
        return None
    if match.group(1) == "":
        first = max(0, size - int(match.group(2)))
        last = size - 1
    else:
        first = int(match.group(1))
        last = size - 1 if match.group(2) == "" else min(int(match.group(2)), size - 1)
        if match.group(2) != "" and int(match.group(2)) < first:
            return None
    if first >= size:
        return UNSATISFIABLE
    return first, last


def _reject_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _route(path: str):
    for pattern, methods in ROUTES:
        match = pattern.match(path)
        if match:
            return methods, match.groupdict()
    return None, {}


class ServiceHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "a3sep/1"
    # Seconds a client may stall mid-request before its connection (and upload lock) is dropped.
    timeout = 120

    @property
    def app(self) -> ServiceApp:
        return self.server.app

    # -- entry points

    def do_GET(self):
        self._handle("GET")

    def do_HEAD(self):
        self._handle("HEAD")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_DELETE(self):
        self._handle("DELETE")

    def do_PATCH(self):
        self._handle("PATCH")

    def do_OPTIONS(self):
        self._handle("OPTIONS")

    def log_message(self, format, *args):
        log.info("%s %s", self.address_string(), format % args)

    def _handle(self, method: str) -> None:
        self._method = method
        self._responded = False
        self._body_left = 0
        try:
            self._body_left = self._announced_length()
            path = urlsplit(self.path).path
            if not path.startswith("/v1/"):
                raise not_found()
            if path != "/v1/health":
                self._authenticate()
            methods, params = _route(path)
            if methods is None:
                raise not_found()
            if method not in methods:
                raise ApiError(405, "method_not_allowed", f"{method} is not allowed here",
                               headers={"Allow": ", ".join(methods)})
            getattr(self, f"_{methods[method]}")(**params)
        except ApiError as error:
            self._send_error(error)
        except IncompleteBody:
            self.close_connection = True
        except Exception as error:
            self._internal(error)

    def _internal(self, error: Exception) -> None:
        # The type and the frames only: an exception's text is not ours to log.
        log.error("internal error answering %s (%s)\n%s", self._method, type(error).__name__,
                  "".join(traceback.format_tb(error.__traceback__)))
        if self._responded:
            self.close_connection = True
            return
        self._send_error(ApiError(500, "internal", "internal server error", True))

    # -- request pieces

    def _announced_length(self) -> int:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise bad_request("chunked request bodies are not supported: send Content-Length")
        value = self.headers.get("Content-Length")
        if value is None:
            return 0
        if not value.isdigit():
            self.close_connection = True
            raise bad_request("Content-Length is not a number")
        return int(value)

    def _authenticate(self) -> None:
        if self.app.token is None:
            return
        scheme, _, given = self.headers.get("Authorization", "").partition(" ")
        # Compared whatever the scheme, so a wrong scheme costs the same time as a wrong token.
        matches = hmac.compare_digest(given.encode("latin-1", "replace"),
                                      self.app.token.encode("ascii"))
        if scheme.lower() != "bearer" or not matches:
            raise ApiError(401, "unauthorized", "missing or wrong token",
                           headers={"WWW-Authenticate": REALM})

    def _read(self, size: int) -> bytes:
        data = self.rfile.read(min(size, self._body_left))
        self._body_left -= len(data)
        return data

    def _read_all(self) -> bytes:
        parts = []
        while self._body_left > 0:
            piece = self._read(_COPY_BYTES)
            if not piece:
                raise IncompleteBody
            parts.append(piece)
        return b"".join(parts)

    def _json_body(self):
        if self._body_left > MAX_JSON_BYTES:
            raise ApiError(413, "too_large",
                           f"the request body is larger than {MAX_JSON_BYTES} bytes")
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise bad_request("Content-Type must be application/json")
        data = self._read_all()
        try:
            return json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
        except ValueError:
            raise bad_request("the body is not valid JSON") from None

    def _empty_body(self) -> None:
        if self._body_left > MAX_JSON_BYTES:
            raise ApiError(413, "too_large",
                           f"the request body is larger than {MAX_JSON_BYTES} bytes")
        self._read_all()

    def _settle_body(self) -> None:
        """Before answering: read what the client still sends if that is small enough, so the
        connection stays usable; otherwise close it rather than read a huge body."""
        if self._body_left <= 0:
            return
        if self._body_left > self.app.limits.chunk_bytes:
            self.close_connection = True
            return
        try:
            drain(self._read, self._body_left)
        except IncompleteBody:
            self.close_connection = True

    # -- responses

    def _begin_response(self, status: int, headers: dict[str, str]) -> None:
        self._settle_body()
        self._responded = True
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()

    def _send_json(self, status: int, body, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(body, allow_nan=False).encode("utf-8")
        self._begin_response(status, {**(headers or {}), "Content-Type": JSON_TYPE,
                             "Content-Length": str(len(data))})
        self.wfile.write(data)

    def _send_empty(self, status: int, headers: dict[str, str] | None = None) -> None:
        self._begin_response(status, headers or {})

    def _send_error(self, error: ApiError) -> None:
        if self._method == "HEAD":
            self._send_empty(error.status, error.headers)
            return
        self._send_json(error.status, {"error": {"code": error.code, "message": error.message,
                                                 "transient": error.transient}}, error.headers)

    # -- endpoints

    def _health(self) -> None:
        self._send_json(200, {"ok": True})

    def _info(self) -> None:
        self._send_json(200, self.app.info())

    def _create(self) -> None:
        body = self._json_body()
        request = CreateRequest.parse(body, self.headers.get("Idempotency-Key"))
        job, created = self.app.store.create(request)
        self._send_json(201 if created else 200, job, {"Location": f"/v1/jobs/{job['job']}"})

    def _upload(self, job: str) -> None:
        length = self._body_left if self.headers.get("Content-Length") is not None else None
        offset = self.app.store.upload(job, self.headers.get("Content-Range"), length, self._read)
        self._send_empty(204, {"Upload-Offset": str(offset)})

    def _upload_offset(self, job: str) -> None:
        self._send_empty(204, {"Upload-Offset": str(self.app.store.upload_offset(job))})

    def _start_job(self, job: str) -> None:
        self._empty_body()
        self._send_json(202, self.app.store.start(job))

    def _status(self, job: str) -> None:
        self._send_json(200, self.app.store.status(job))

    def _delete(self, job: str) -> None:
        self.app.store.delete(job)
        self._send_empty(204)

    def _stem(self, job: str, n: str) -> None:
        stem = self.app.store.stem(job, int(n))
        try:
            file = open(stem.path, "rb")
        except FileNotFoundError:
            raise unknown_job() from None  # deleted or expired since the lookup
        with file:
            self._send_stem(stem, int(n), file)

    def _analysis(self, job: str) -> None:
        path = self.app.store.analysis(job)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            raise unknown_job() from None  # deleted or expired since the lookup
        # The file is already the JSON body; sent as it is, so its ETag is its SHA-256.
        self._begin_response(200, {"Content-Type": JSON_TYPE, "Content-Length": str(len(data)),
                                   "ETag": f'"{hashlib.sha256(data).hexdigest()}"'})
        self.wfile.write(data)

    def _send_stem(self, stem, n: int, file) -> None:
        headers = {"Content-Type": "audio/flac", "Accept-Ranges": "bytes",
                   "ETag": f'"{stem.sha256}"',
                   "Content-Disposition": f'attachment; filename="{n} - {stem.name}.flac"'}
        piece = parse_range(self.headers.get("Range"), stem.size)
        if piece == UNSATISFIABLE:
            raise ApiError(416, "range_not_satisfiable",
                           "the range starts after the end of the file",
                           headers={"Content-Range": f"bytes */{stem.size}"})
        if piece is None:
            first, last, status = 0, stem.size - 1, 200
        else:
            (first, last), status = piece, 206
            headers["Content-Range"] = f"bytes {first}-{last}/{stem.size}"
        headers["Content-Length"] = str(last - first + 1)
        self._begin_response(status, headers)
        file.seek(first)
        left = last - first + 1
        while left > 0:
            block = file.read(min(left, _COPY_BYTES))
            if not block:
                self.close_connection = True  # the file shrank under us; the client re-checks
                return
            self.wfile.write(block)
            left -= len(block)


class ServiceServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, app: ServiceApp):
        self.app = app
        super().__init__(address, ServiceHandler)

    def handle_error(self, request, client_address):
        # The default prints a traceback with the request's details to stderr.
        log.error("connection error from %s", client_address[0])


def make_server(app: ServiceApp, host: str, port: int) -> ServiceServer:
    return ServiceServer((host, port), app)
