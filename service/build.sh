#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the separation service image, or with --check only lints the recipe.
#
#   service/build.sh [VERSION]          build ghcr.io/a3-audio/a3-stem-separator:VERSION
#   service/build.sh --check [--strict] static checks, no container engine needed
#
# VERSION defaults to the nearest v* tag without the v (v03.4 -> 03.4), else "dev".
# --strict also fails while the lock has unhashed entries or the base has no digest (CI).
# Environment: A3SEP_ENGINE (podman|docker, default: podman if present), A3SEP_IMAGE_NAME,
# PYTHON for --check (default python3). Big builds: point TMPDIR at a disk with room, podman
# stages layers there.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
# shellcheck source=engine.sh
source "$(dirname "${BASH_SOURCE[0]}")/engine.sh"

PYTHON=${PYTHON:-python3}

lint() {
    local strict=$1 scripts=("$SERVICE_DIR"/*.sh)
    for script in "${scripts[@]}"; do
        bash -n "$script"
    done
    if command -v shellcheck >/dev/null 2>&1; then
        shellcheck -x "${scripts[@]}"
    else
        echo "shellcheck not found: bash -n only"
    fi
    if command -v hadolint >/dev/null 2>&1; then
        hadolint "$SERVICE_DIR/Containerfile"
    else
        echo "hadolint not found: tests/test_image_static.py only"
    fi
    "$PYTHON" "$SERVICE_DIR/pins.py" ${strict:+--strict} \
        "$SERVICE_DIR/requirements.lock" "$BASE_REF_FILE"
    (cd "$REPO_DIR" && "$PYTHON" -m unittest -q \
        tests.test_image_pins tests.test_image_static tests.test_image_lock tests.test_image_workflow)
}

default_version() {
    local tag
    if tag=$(git -C "$REPO_DIR" describe --tags --abbrev=0 --match 'v*' 2>/dev/null); then
        echo "${tag#v}"
    else
        echo dev
    fi
}

build() {
    local version=$1 engine revision
    engine=$(find_engine)
    revision=$(git -C "$REPO_DIR" rev-parse HEAD)
    local format=()
    # podman's default OCI format drops HEALTHCHECK.
    [ "$(basename "$engine")" = podman ] && format=(--format docker)
    "$engine" build "${format[@]}" \
        --file "$SERVICE_DIR/Containerfile" \
        --platform linux/amd64 \
        --build-arg "BASE_IMAGE=$(base_ref)" \
        --build-arg "VERSION=$version" \
        --build-arg "REVISION=$revision" \
        --tag "$IMAGE_NAME:$version" \
        "$REPO_DIR"
    echo "built $IMAGE_NAME:$version ($revision)"
}

case "${1:-}" in
    --check)
        strict=""
        [ "${2:-}" = --strict ] && strict=1
        lint "$strict"
        ;;
    -h|--help)
        sed -n '5,15p' "${BASH_SOURCE[0]}"
        ;;
    -*)
        echo "unknown option $1" >&2
        exit 2
        ;;
    *)
        build "${1:-$(default_version)}"
        ;;
esac
