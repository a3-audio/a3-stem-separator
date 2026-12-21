# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""The body of GET /v1/info (API v1 section 3.2), generated from the registry."""
import os
from dataclasses import dataclass
from typing import Mapping

from stemseparator import cost
from stemseparator.analysis import local as analyzer
from stemseparator.local_separator import DeviceInfo
from stemseparator.pipeline import OUTPUT_SAMPLE_RATE
from stemseparator.remote import runner
from stemseparator.remote.registry import DEFAULT_MODEL_SET, MODEL_SETS, MODELS, MSST_COMMIT
from stemseparator.service.jobs import FORMATS, Limits

API_MAJOR, API_MINOR = 1, 2
CHANNELS = (1, 2)
# Set by the image build (13.6c); a source checkout reports what it is.
IMAGE_VERSION_ENV = "A3SEP_IMAGE_VERSION"
IMAGE_REVISION_ENV = "A3SEP_IMAGE_REVISION"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class ImageInfo:
    version: str
    revision: str


def image_from_environment(environ: Mapping[str, str] = os.environ) -> ImageInfo:
    return ImageInfo(environ.get(IMAGE_VERSION_ENV) or UNKNOWN,
                     environ.get(IMAGE_REVISION_ENV) or UNKNOWN)


def weights_ready(model_set: str) -> bool:
    return all(path.is_file()
               for model in MODEL_SETS[model_set].models
               for _, path in runner.weights_files(MODELS[model]))


def _model_set(name: str) -> dict:
    chosen = MODEL_SETS[name]
    return {"name": name, "default": name == DEFAULT_MODEL_SET, "stems": list(chosen.stem_names),
            "checkpoint_runs": cost.checkpoint_runs(name), "weights_ready": weights_ready(name),
            "models": [{"name": model, "licence": MODELS[model].licence}
                       for model in chosen.models]}


def build_info(limits: Limits, image: ImageInfo, device: DeviceInfo) -> dict:
    return {
        "api": {"major": API_MAJOR, "minor": API_MINOR},
        "image": {"version": image.version, "revision": image.revision,
                  "msst_commit": MSST_COMMIT},
        "device": {"kind": device.kind, "name": device.name, "memory_gb": device.memory_gb},
        "model_sets": [_model_set(name) for name in MODEL_SETS],
        "analyzers": [analyzer.describe()],
        "limits": {"max_seconds": limits.max_seconds,
                   "max_upload_bytes": limits.max_upload_bytes,
                   "chunk_bytes": limits.chunk_bytes, "formats": list(FORMATS),
                   "channels": list(CHANNELS), "output_sample_rate": OUTPUT_SAMPLE_RATE,
                   "upload_idle_seconds": limits.upload_idle_seconds,
                   "job_timeout_seconds": limits.job_timeout_seconds,
                   "result_ttl_seconds": limits.result_ttl_seconds,
                   "max_queued_jobs": limits.max_queued_jobs},
        "cost_hint": {"gpu_seconds_per_audio_second_per_run": cost.GPU_SECONDS_PER_AUDIO_SECOND,
                      "measured": False},
    }
