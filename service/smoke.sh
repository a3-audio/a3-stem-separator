#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
#
# CPU smoke test of a built image, no GPU and no weights download:
#
#   service/smoke.sh IMAGE:TAG VERSION [PORT]
#
# Checks the image metadata (non-root user, labels), starts it with a throwaway token on CPU,
# lets service/smoke_client.py walk the API without starting a separation, runs
# `a3sep-warm --dry-run`, and waits for the HEALTHCHECK. Needs python3 on the host.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
# shellcheck source=engine.sh
source "$(dirname "${BASH_SOURCE[0]}")/engine.sh"

image=${1:?usage: smoke.sh IMAGE:TAG VERSION [PORT]}
version=${2:?usage: smoke.sh IMAGE:TAG VERSION [PORT]}
port=${3:-18000}
engine=$(find_engine)
name="a3sep-smoke-$$"
token="smoke-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')"

fail() {
    echo "FAIL $*" >&2
    exit 1
}

cleanup() {
    local status=$?
    if [ "$status" -ne 0 ]; then
        "$engine" logs "$name" 2>&1 | tail -n 50 || true
    fi
    "$engine" rm -f -v "$name" >/dev/null 2>&1 || true
}
trap cleanup EXIT

user=$("$engine" image inspect --format '{{.Config.User}}' "$image")
case "${user%%:*}" in
    ""|0|root) fail "the image runs as root ($user)" ;;
esac
echo "ok  user $user"
label=$("$engine" image inspect --format '{{index .Config.Labels "org.opencontainers.image.version"}}' "$image")
[ "$label" = "$version" ] || fail "version label $label, expected $version"
echo "ok  label version $label"

# Extra run options only for engines whose storage cannot keep file ownership (rootless podman
# on an NTFS/fuseblk graphroot shows every image file as root); CI leaves it empty, so the
# image's own volume ownership is what gets tested there.
read -ra extra <<<"${A3SEP_SMOKE_RUN_ARGS:-}"
"$engine" run -d --name "$name" -e A3SEP_TOKEN="$token" -e A3SEP_DEVICE=cpu \
    -p "127.0.0.1:$port:8000" "${extra[@]}" "$image" >/dev/null

A3SEP_TOKEN="$token" python3 "$SERVICE_DIR/smoke_client.py" 127.0.0.1 "$port" "$version" cpu

"$engine" exec "$name" a3sep-warm --dry-run --set space4 >/dev/null \
    || fail "a3sep-warm --dry-run"
echo "ok  a3sep-warm --dry-run"

"$engine" exec "$name" python /usr/local/bin/a3sep-healthcheck || fail "healthcheck"
echo "ok  healthcheck"
echo "image smoke passed: $image"
