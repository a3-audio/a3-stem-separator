# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Sourced by build.sh, smoke.sh and lock.sh: which container engine, and where the pins live.
# shellcheck shell=bash
# REPO_DIR and IMAGE_NAME are read by the scripts that source this file.
# shellcheck disable=SC2034

SERVICE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_DIR=$(dirname "$SERVICE_DIR")
BASE_REF_FILE="$SERVICE_DIR/base-image.ref"
IMAGE_NAME=${A3SEP_IMAGE_NAME:-ghcr.io/a3-audio/a3-stem-separator}

# podman first: it builds rootless, and it is what the maintainer's machines have.
find_engine() {
    if [ -n "${A3SEP_ENGINE:-}" ]; then
        echo "$A3SEP_ENGINE"
    elif command -v podman >/dev/null 2>&1; then
        echo podman
    elif command -v docker >/dev/null 2>&1; then
        echo docker
    else
        echo "no container engine: install podman or docker" >&2
        return 1
    fi
}

base_ref() {
    tr -d '[:space:]' <"$BASE_REF_FILE"
}
