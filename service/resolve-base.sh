#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Pins the base image: asks Docker Hub for the current digest of the tag in base-image.ref and
# writes tag@digest back. Needs only curl and python3, no container engine. Run it when the base
# should move (security updates), then rebuild and commit the new ref.
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
# shellcheck source=engine.sh
source "$(dirname "${BASH_SOURCE[0]}")/engine.sh"

ref=$(base_ref)
tagged=${ref%@*}
case "$tagged" in
    docker.io/library/*) ;;
    *) echo "resolve-base.sh only knows docker.io/library images, not $tagged" >&2; exit 1 ;;
esac
repository=${tagged#docker.io/}
repository=${repository%:*}
tag=${tagged##*:}

token=$(curl -fsS "https://auth.docker.io/token?service=registry.docker.io&scope=repository:$repository:pull" \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["token"])')
# The index digest, not one platform's manifest: that is what `pull name@digest` resolves.
digest=$(curl -fsSI -H "Authorization: Bearer $token" \
    -H "Accept: application/vnd.oci.image.index.v1+json" \
    -H "Accept: application/vnd.docker.distribution.manifest.list.v2+json" \
    "https://registry-1.docker.io/v2/$repository/manifests/$tag" \
    | tr -d '\r' | awk 'tolower($1) == "docker-content-digest:" { print $2 }')
if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    echo "no digest for $tagged" >&2
    exit 1
fi
echo "$tagged@$digest" >"$BASE_REF_FILE"
echo "$tagged@$digest"
