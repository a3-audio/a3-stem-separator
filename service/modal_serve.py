# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Runs the published A³ stem separation image on Modal and serves its HTTP API (api-v1.md).

Deploy from any machine that has the Modal client (this file is the only Python involved; the
customer's Tunes machine needs none):

    pip install modal && modal setup
    modal secret create a3-separator A3SEP_TOKEN=$(openssl rand -hex 32)   # note the token: Tunes needs it
    A3SEP_IMAGE=ghcr.io/a3-audio/a3-stem-separator:03.5 modal deploy service/modal_serve.py

The image must be public (or Modal needs a registry secret) and named by its version, never `latest`.
Then, once, fetch the weights into the volume (the image name is needed here too):

    A3SEP_IMAGE=ghcr.io/a3-audio/a3-stem-separator:03.5 modal run service/modal_serve.py::warm --model-set space4

Tunes: the server address is printed by `modal deploy` (https://<workspace>--a3-stem-separator-serve.modal.run).

One container only (`max_containers=1`): the server keeps its jobs in memory, so a second container would
not know the first one's jobs. Parallel polls share that one container through `modal.concurrent`.
"""
import os
import subprocess

import modal

app = modal.App("a3-stem-separator")
weights = modal.Volume.from_name("a3-stem-separator-weights", create_if_missing=True)
# Modal imports this file again inside the container, where the caller's environment is not: the name
# travels in the image's own environment, so the second import finds it.
IMAGE_REF = os.environ.get("A3SEP_IMAGE", "")
if modal.is_local() and not IMAGE_REF:
    raise SystemExit("A3SEP_IMAGE is not set. Name the image by its version, e.g.\n"
                     "  A3SEP_IMAGE=ghcr.io/a3-audio/a3-stem-separator:03.5 modal deploy service/modal_serve.py")
image = modal.Image.from_registry(IMAGE_REF).entrypoint([]).env({"A3SEP_IMAGE": IMAGE_REF})
secret = modal.Secret.from_name("a3-separator")  # holds A3SEP_TOKEN, never the token itself here


@app.function(image=image, gpu=["A10", "L4"], volumes={"/weights": weights}, secrets=[secret],
              max_containers=1, scaledown_window=120, timeout=3600)
@modal.concurrent(max_inputs=32)
@modal.web_server(8000, startup_timeout=300)
def serve() -> None:
    subprocess.Popen(["a3sep-serve"])


@app.function(image=image, volumes={"/weights": weights}, secrets=[secret], timeout=3600)
def warm(model_set: str = "space4") -> None:
    subprocess.run(["a3sep-warm", "--set", model_set], check=True)
    weights.commit()
