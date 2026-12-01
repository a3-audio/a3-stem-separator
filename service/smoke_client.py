# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The smoke test's client: walks a running server through the parts of API v1 that need no
separation (health, auth, info, create, upload, resume, status, delete). It never starts a job:
that would fetch gigabytes of weights and run the models. Standard library only.

    python3 service/smoke_client.py HOST PORT VERSION DEVICE_KIND   (token from A3SEP_TOKEN)
"""
import hashlib
import http.client
import io
import json
import os
import sys
import time
import wave

READY_SECONDS = 300.0
POLL_SECONDS = 1.0


class SmokeFailure(Exception):
    pass


def tiny_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(44100)
        file.writeframes(b"\x00\x00" * 2 * 4410)
    return buffer.getvalue()


class Smoke:
    def __init__(self, host: str, port: int, token: str, say=print):
        self.host, self.port, self.token, self.say = host, port, token, say

    def request(self, method: str, path: str, body: bytes | None = None,
                headers: dict | None = None, auth: bool = True):
        headers = dict(headers or {})
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        connection = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def expect(self, what: str, status: int, wanted: int) -> None:
        if status != wanted:
            raise SmokeFailure(f"{what}: {status}, expected {wanted}")
        self.say(f"ok  {what}: {status}")

    def wait_for(self, what: str, attempt, deadline_seconds: float = READY_SECONDS):
        deadline = time.monotonic() + deadline_seconds
        while True:
            try:
                result = attempt()
                if result is not None:
                    return result
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise SmokeFailure(f"{what}: not within {deadline_seconds:.0f} s")
            time.sleep(POLL_SECONDS)

    def health(self) -> None:
        def attempt():
            status, _, _ = self.request("GET", "/v1/health", auth=False)
            return status if status == 200 else None
        self.expect("GET /v1/health", self.wait_for("health", attempt), 200)

    def info(self, version: str, device_kind: str) -> dict:
        status, _, _ = self.request("GET", "/v1/info", auth=False)
        self.expect("GET /v1/info without a token", status, 401)
        status, _, body = self.request("GET", "/v1/info")
        self.expect("GET /v1/info", status, 200)
        info = json.loads(body)
        checks = {"api.major": (info["api"]["major"], 1),
                  "image.version": (info["image"]["version"], version),
                  "device.kind": (info["device"]["kind"], device_kind)}
        for field, (got, wanted) in checks.items():
            if got != wanted:
                raise SmokeFailure(f"/v1/info {field} is {got!r}, expected {wanted!r}")
        self.say(f"ok  info: image {info['image']['version']} ({info['image']['revision']}), "
                 f"{info['device']['kind']}, sets {[s['name'] for s in info['model_sets']]}")
        return info

    def job_round_trip(self, upload: bytes) -> None:
        digest = hashlib.sha256(upload).hexdigest()
        body = json.dumps({"model_set": "space4", "bytes": len(upload), "sha256": digest,
                           "format": "wav"}).encode()
        headers = {"Content-Type": "application/json", "Idempotency-Key": f"{digest}:space4"}

        def create():
            status, _, answer = self.request("POST", "/v1/jobs", body, headers)
            if status == 503:  # warming_up until the separator's preflight passed
                return None
            return status, answer
        status, answer = self.wait_for("the separator's warm-up", create)
        self.expect("POST /v1/jobs", status, 201)
        job = json.loads(answer)["job"]
        path = f"/v1/jobs/{job}"
        status, answer_headers, _ = self.request(
            "PUT", f"{path}/upload", upload,
            {"Content-Range": f"bytes 0-{len(upload) - 1}/{len(upload)}"})
        self.expect("PUT upload", status, 204)
        status, answer_headers, _ = self.request("HEAD", f"{path}/upload")
        self.expect("HEAD upload", status, 204)
        if answer_headers.get("Upload-Offset") != str(len(upload)):
            raise SmokeFailure(f"Upload-Offset {answer_headers.get('Upload-Offset')!r}")
        status, _, answer = self.request("GET", path)
        self.expect("GET job", status, 200)
        if json.loads(answer)["state"] != "uploading":
            raise SmokeFailure(f"job state {json.loads(answer)['state']!r}, expected uploading")
        self.expect("DELETE job", self.request("DELETE", path)[0], 204)
        self.expect("GET deleted job", self.request("GET", path)[0], 404)


def main(argv: list[str], environ=os.environ) -> int:
    host, port, version, device_kind = argv
    smoke = Smoke(host, int(port), environ["A3SEP_TOKEN"])
    try:
        smoke.health()
        smoke.info(version, device_kind)
        smoke.job_round_trip(tiny_wav())
    except SmokeFailure as failure:
        print(f"FAIL {failure}", file=sys.stderr)
        return 1
    print("smoke passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
