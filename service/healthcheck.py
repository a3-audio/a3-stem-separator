# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The image's HEALTHCHECK: GET /v1/info on loopback with the container's own token.

Exit 0 when the server answers 200 with API major 1, else 1. Standard library only; the token is
read from A3SEP_TOKEN and never printed.
"""
import json
import os
import sys
import urllib.error
import urllib.request

TIMEOUT_SECONDS = 5


def main() -> int:
    port = os.environ.get("A3SEP_PORT") or "8000"
    headers = {}
    token = os.environ.get("A3SEP_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/info", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            info = json.load(response)
    except urllib.error.HTTPError as error:
        print(f"unhealthy: /v1/info answered {error.code}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"unhealthy: {type(error).__name__}", file=sys.stderr)
        return 1
    if info.get("api", {}).get("major") != 1:
        print("unhealthy: not API v1", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
