# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Modal app: one GPU function that separates a track, one CPU function that proves the deploy.

Deploy with `modal deploy modal_app.py`. Only the registry is imported at module level: every
container imports this file, and the ping image carries neither numpy nor torch.
"""
import modal

from stemseparator.remote.registry import MSST_COMMIT, MSST_DIR, MSST_REPO, WEIGHTS_DIR

app = modal.App("stemseparator")
weights = modal.Volume.from_name("stemseparator-weights", create_if_missing=True)

# torch 2.11.0: the newest torch that matches the last torchaudio release (2.11.0), which
# demucs 4.0.0 pulls in; CUDA 13.0 wheels for Python 3.11, within Modal's CUDA 13.3 driver.
# librosa: MSST's models/bs_roformer package imports it. PoPE-pytorch (+ einx, torch-einops-utils,
# approved 2026-10-29): BS PolarFormer's use_pope; torch-einops-utils 0.1.37, not the 3-day-old 0.2.0. build-essential: demucs needs diffq,
# which has no Python 3.11 wheel and compiles a Cython extension.
# beat-this, transformers, timm, torchvision: the analyze job's models (kept equal to
# service/requirements.in by tests/test_image_lock.py).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .uv_pip_install("torch==2.11.0", "torchaudio==2.11.0", "numpy", "soundfile", "scipy",
                    "ml_collections", "omegaconf==2.2.3", "pyyaml", "einops==0.8.1",
                    "beartype==0.14.1", "rotary_embedding_torch==0.3.5", "tqdm", "librosa",
                    "demucs==4.0.0", "PoPE-pytorch==0.2.1", "einx[torch]==0.4.3",
                    "torch-einops-utils==0.1.37", "beat-this==1.1.0", "transformers==4.57.6",
                    "timm==1.0.31", "torchvision==0.26.0")
    .run_commands(f"git clone {MSST_REPO} {MSST_DIR}",
                  f"git -C {MSST_DIR} checkout {MSST_COMMIT}")
    .add_local_python_source("stemseparator")
)

ping_image = modal.Image.debian_slim(python_version="3.11").add_local_python_source("stemseparator")


def _commit_new_weights(downloaded: bool) -> None:
    if not downloaded:
        return
    try:
        weights.commit()
    except Exception as error:
        # The files are already usable in this container; a failed commit (two cold starts
        # committing at once) only costs a download next time, not this track.
        print(f"weights volume commit failed, continuing: {error!r}", flush=True)


# memory=16384 fits every set at the 20-min cap: the largest holds the mix, one 6-stem result
# (BS-RoFormer SW, ~2.5 GB), a float64 sum of the picked stems and the output set.
@app.function(image=image, gpu=["A10", "L4"], volumes={WEIGHTS_DIR: weights}, timeout=1800,
              max_containers=4, scaledown_window=60, memory=16384)
def separate(upload: bytes, model_set: str) -> dict:
    from stemseparator import transport
    from stemseparator.remote import separate_local

    separation = separate_local.separate_local(upload, model_set,
                                               separate_local.torch_device("cuda"),
                                               on_downloaded=_commit_new_weights)
    return transport.encode_result(separation.stems, separation.gpu_seconds, separation.gpu,
                                   separation.sample_rate, separation.residual_db,
                                   separation.stem_names)


@app.function(image=ping_image)
def ping() -> str:
    return "ok"
