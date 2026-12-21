# A³ stem separation service: HTTP API v1

API version: **1.2**

Version 1.2 adds the **prepare** job (section 3.11): one upload of the stereo original, and one job
separates it and analyses it. The grid, tempo and hot cues from the original are readable while the
separation still runs; the stems and the 3D events from the stems follow in the same job.

Version 1.1 adds the **analyze** job (section 3.10): beats, downbeats, tempo and events (build-up,
roll, drop, breakdown) of a track or of its four stems, through the same create/upload/start/poll
path as a separation. A 1.0 client keeps working unchanged (section 9 and 13).

This is the contract between the separation server (Python, inside the A³ image) and its
clients (first of all A³ Tunes, C++). Both sides are written from this document alone. The JSON
files in [`api-v1/examples/`](api-v1/examples/) are part of the contract: every response shape
and every error code has a fixture, and `transcript.json` is one complete job, request by
request. Where this text and a fixture disagree, that is a bug in both; the test
`tests/test_api_v1_fixtures.py` keeps them together.

The words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

## 1. Conventions

- **Base URL**: whatever the user enters (e.g. `https://sep.example.org`). Every path below is
  appended to it; every path of this version starts with `/v1/`.
- **Transport**: HTTP/1.1. HTTPS in general; the client decides where plain `http://` is allowed
  (not part of the server contract).
- **JSON**: UTF-8, RFC 8259, no `NaN`/`Infinity`. Requests with a JSON body MUST send
  `Content-Type: application/json`; JSON responses carry
  `Content-Type: application/json; charset=utf-8`. A JSON request body larger than 65536 bytes is
  refused with `413 too_large`.
- **Fields**: every field listed for a shape is always present; a field that does not apply holds
  `null`. Both sides MUST ignore fields they do not know (that is how minor versions add fields,
  section 9).
- **Header names** are case-insensitive (HTTP); this document and the fixtures spell them as
  shown.
- **Times**: RFC 3339 in UTC with a `Z` and whole seconds, e.g. `2026-11-30T20:00:00Z`.
- **Hashes**: SHA-256 as 64 lower-case hex digits.
- **Job id**: an opaque string matching `^[A-Za-z0-9_-]{1,64}$` (the reference server uses
  `j_` + 32 hex digits). The client puts it into paths as it is and never interprets it.
- **Sizes**: bytes, as JSON integers.

## 2. Authentication

- Every request MUST carry `Authorization: Bearer <token>`, except `GET /v1/health`.
- The token is one string of visible ASCII characters (`%x21-7E`), at most 256 of them. The
  scheme name `Bearer` is matched case-insensitively.
- The server reads its token from the environment variable `A3SEP_TOKEN`. Without one it refuses
  to start, unless it binds to `127.0.0.1` only (`A3SEP_BIND=127.0.0.1`) and
  `A3SEP_ALLOW_NO_TOKEN=1` is set; then it accepts requests without `Authorization`.
- The server compares in constant time. The token never appears in a log line or a response.
- A missing or wrong token gives `401 unauthorized` with the header
  `WWW-Authenticate: Bearer realm="a3sep"`. Authentication is checked before anything else under
  `/v1/` (so an unknown job under a wrong token is `401`, not `404`).

## 3. Endpoints

<!-- endpoints -->
| Endpoint | Purpose | Success |
|---|---|---|
| `GET /v1/health` | liveness for proxies and load balancers; no auth | `200`, shape `health` |
| `GET /v1/info` | versions, device, model sets, limits, cost hint | `200`, shape `info` |
| `POST /v1/jobs` | create a job (or find the existing one for the key) | `201` new / `200` existing, shape `job` |
| `PUT /v1/jobs/{job}/upload` | one chunk of the track | `204`, header `Upload-Offset` |
| `HEAD /v1/jobs/{job}/upload` | how many bytes arrived | `204`, header `Upload-Offset` |
| `POST /v1/jobs/{job}/start` | all bytes are in: check and queue | `202`, shape `status` |
| `GET /v1/jobs/{job}` | status (poll) | `200`, shape `status` |
| `GET /v1/jobs/{job}/stems/{n}` | stem `n` = 1..4 as FLAC; `Range` supported | `200` / `206`, `audio/flac` |
| `GET /v1/jobs/{job}/analysis` | the result of an analyze job (1.1); of a prepare job, also its grid while it runs (1.2) | `200`, shape `analysis` |
| `DELETE /v1/jobs/{job}` | cancel if needed and delete everything of the job | `204` |

Anything else: a path that is not listed gives `404 not_found`; a listed path with another
method gives `405 method_not_allowed` with an `Allow` header. A path outside `/v1/` is
`404 not_found` without authentication (a v1-only server answers `/v2/...` that way).

### 3.1 `GET /v1/health`

No auth, no request body. Answers as soon as the process serves HTTP, also while it is warming
up. `200`:

<!-- shape: health -->
| Field | Type | Meaning |
|---|---|---|
| `ok` | boolean | always `true` |

### 3.2 `GET /v1/info`

`200`, shape `info`. The client calls it before every separation (one cheap request) and checks
the version rule of section 9 before it uploads anything.

<!-- shape: info -->
| Field | Type | Meaning |
|---|---|---|
| `api` | object | the API version this server speaks under `/v1/` |
| `api.major` | integer | always `1` under `/v1/` |
| `api.minor` | integer | `2` for this document; grows with compatible additions |
| `image` | object | what is running |
| `image.version` | string | the A³ image version, e.g. `03.4` (the separator's tag without `v`) |
| `image.revision` | string | `git describe` of the separator source in the image |
| `image.msst_commit` | string | the full 40-digit MSST commit (`registry.MSST_COMMIT`) |
| `device` | object | where separation runs |
| `device.kind` | string | `cuda` or `cpu` |
| `device.name` | string | e.g. `NVIDIA A10`; `cpu` for the CPU |
| `device.memory_gb` | number or null | GPU memory in GB; `null` for the CPU or when unknown |
| `model_sets` | array | every model set the server offers, in the registry's order |
| `model_sets[].name` | string | the registry key (`registry.MODEL_SETS`), e.g. `space4` |
| `model_sets[].default` | boolean | `true` for exactly one set (`registry.DEFAULT_MODEL_SET`) |
| `model_sets[].stems` | array of string | the four stem names in bus order (the set's `stem_names`) |
| `model_sets[].checkpoint_runs` | integer | `cost.checkpoint_runs(name)` |
| `model_sets[].weights_ready` | boolean | all weights of the set are on the server's disk |
| `model_sets[].models` | array | the set's models in run order (`ModelSet.models`) |
| `model_sets[].models[].name` | string | the registry key of the model (`registry.MODELS`) |
| `model_sets[].models[].licence` | string | `ModelSpec.licence`, verbatim |
| `analyzers` | array | the analyze jobs the server runs (1.1); one entry today |
| `analyzers[].name` | string | `a3-analyze`, as `analyzer.name` in the result |
| `analyzers[].version` | string | as `analyzer.version` in the result |
| `analyzers[].beats` | string | the beat tracker, `beat-this` |
| `analyzers[].events` | string | the event rules, `a3-features-1` |
| `analyzers[].cues` | string | the cue model and its weights revision, `cue-detr@caca89a` |
| `analyzers[].inputs` | array of string | `mix` and `stems`: what an analyze job may upload (section 3.10) |
| `analyzers[].weights_ready` | boolean | the beat tracker's and the cue model's weights are on the server's disk |
| `analyzers[].models` | array | the models an analysis runs |
| `analyzers[].models[].name` | string | e.g. `beat-this-final0` |
| `analyzers[].models[].licence` | string | as published next to the weights, verbatim |
| `limits` | object | what the server accepts |
| `limits.max_seconds` | number | longest track in seconds (`pipeline.MAX_SECONDS`, 1200) |
| `limits.max_upload_bytes` | integer | largest upload; default 536870912 (512 MiB) |
| `limits.chunk_bytes` | integer | largest chunk in one `PUT`; default 33554432 (32 MiB) |
| `limits.formats` | array of string | accepted upload formats: `flac`, `wav`, `aiff` |
| `limits.channels` | array of integer | accepted channel counts: `1`, `2` |
| `limits.output_sample_rate` | integer | sample rate of every stem: 44100 |
| `limits.upload_idle_seconds` | integer | an `uploading` job without a chunk for this long is deleted; default 600 |
| `limits.job_timeout_seconds` | integer | a running separation is stopped after this; default 1800 |
| `limits.result_ttl_seconds` | integer | a finished job is kept this long; default 3600 |
| `limits.max_queued_jobs` | integer | queued jobs (not counting the running one) before `429 busy`; a server setting, default 8 |
| `cost_hint` | object | for the client's cost estimate |
| `cost_hint.gpu_seconds_per_audio_second_per_run` | number | `cost.GPU_SECONDS_PER_AUDIO_SECOND` |
| `cost_hint.measured` | boolean | `false` while the figure is the code's placeholder; `true` once the server measured it on its own device |

The client multiplies `audio seconds × gpu_seconds_per_audio_second_per_run × checkpoint_runs`
for a GPU-time estimate. Prices are the client's business; the server reports none.

### 3.3 `POST /v1/jobs`

Headers: `Authorization`, `Content-Type: application/json`, `Idempotency-Key` (section 6).
Body:

<!-- shape: create_job_request -->
| Field | Type | Meaning |
|---|---|---|
| `kind` | string or null | `separate`, `analyze` (1.1) or `prepare` (1.2); absent or `null` is `separate`, so a 1.0 body is a separation |
| `model_set` | string or null | a `model_sets[].name` from `/v1/info` for `separate` and `prepare`; `null` (or absent) for `analyze` |
| `bytes` | integer | size of the track file, 1..`max_upload_bytes` |
| `sha256` | string | SHA-256 of the whole track file, exactly the bytes that will be uploaded |
| `format` | string | `flac`, `wav` or `aiff`: what the client believes the file is |
| `stems` | array of string or null | `analyze` only (1.1): the four stem names in the upload's channel-pair order, or `null` when the upload is the mix; must be `null` (or absent) for `separate` and `prepare` |

Checks, in this order: `400 bad_request` (body not JSON, a field missing or of the wrong type,
`sha256` not 64 lower-case hex, `Idempotency-Key` missing or not `<sha256>:<model_set>` of this
body; `<sha256>:analyze` for an analysis; `<sha256>:prepare:<model_set>` for a prepare job; `kind`
unknown; `model_set` given for an analysis, or missing for a separation or a prepare job; `stems`
given for a separation or a prepare job; `stems` not four names covering the roles of section
3.10; an analysis or a prepare job on a server without an analyzer), `413 too_large` (`bytes`
above the limit), `415 unsupported_format` (`format` not in the list), `422 unknown_model_set`
(separations and prepare jobs),
`503 warming_up`, `507 no_space`, `429 busy`.

`201` (new job) or `200` (the job this key already names, in whatever state it is), shape `job`:

<!-- shape: job -->
| Field | Type | Meaning |
|---|---|---|
| `job` | string | the job id |
| `kind` | string | `separate`, `analyze` (1.1) or `prepare` (1.2) |
| `state` | string | the job's state (section 4); `uploading` for a new job |
| `chunk_bytes` | integer | the largest chunk this job takes (equals `limits.chunk_bytes`) |
| `upload_offset` | integer | bytes received so far; `0` for a new job |
| `expires_at` | string or null | as in the status (section 3.7) |

The response also carries `Location: /v1/jobs/{job}`.

### 3.4 `PUT /v1/jobs/{job}/upload`

One chunk. Headers: `Authorization`, `Content-Type: application/octet-stream`,
`Content-Length: <n>`, `Content-Range: bytes <first>-<last>/<total>`. Body: the raw bytes
`first..last` (inclusive) of the track file.

Rules, checked in this order:
1. Job unknown or expired: `404 unknown_job`.
2. Job not `uploading`: `409 wrong_state`.
3. `Content-Range` missing or malformed, `total` not the job's `bytes`, `last < first`,
   `last >= total`, or `Content-Length` (and the body actually read) not `last - first + 1`:
   `400 bad_request`.
4. `last - first + 1 > chunk_bytes`: `413 too_large`.
5. `last < Upload-Offset` (the chunk already arrived, e.g. a retry after a lost `204`): accepted
   and ignored, `204`, offset unchanged. The bytes are not compared; the hash check at `start`
   catches any difference.
6. `first != Upload-Offset` (a gap or a partial overlap): `409 offset_mismatch`; the response
   carries the current `Upload-Offset` header, the client continues from there.
7. Otherwise the server stores the chunk: `204`, `Upload-Offset: last + 1`.

A chunk counts only when it arrived completely: a broken connection in the middle of a chunk
leaves `Upload-Offset` where it was. Every accepted chunk resets the upload idle timer.

### 3.5 `HEAD /v1/jobs/{job}/upload`

`204` with `Upload-Offset: <bytes received>`. Allowed in every state; after `start` it equals
`bytes`. A HEAD error response has the status and headers only, no body (HTTP); the client maps
`404` to `unknown_job` and `401` to `unauthorized`.

### 3.6 `POST /v1/jobs/{job}/start`

No request body (or an empty one). The server:
1. answers `409 wrong_state` if the job is `uploading` with `Upload-Offset < bytes`;
2. if the job has already left `uploading`, answers `202` with its current status and does
   nothing else (a client that lost the first `202` may send `start` again);
3. compares size and SHA-256 of what arrived with the job's `bytes`/`sha256`:
   `409 checksum_mismatch`;
4. reads the file's header without decoding the audio: format by magic bytes and header (`FLAC`
   → `flac`; `WAV`, `WAVEX`, `RF64` → `wav`; `AIFF` → `aiff`, as `audio_io.ACCEPTED_HEADER_FORMATS`);
   not one of them, not the declared `format`, or a channel count other than 1 or 2 (8 for an
   analysis of stems, 1 or 2 for an analysis of the mix): `415 unsupported_format`; no audio
   frames: `415 unsupported_format`;
5. `frames / sample_rate > max_seconds`: `422 too_long`;
6. queues the job: `202`, shape `status`, `state` `queued`.

After a `409 checksum_mismatch`, `415` or `422` the server deletes the job (as `DELETE`); the
client creates a new one if it wants to try again.

Any sample rate libsndfile reads is accepted: the server resamples to 44100 Hz before the models
run, as the Modal function does today (`runner.resample`). A mono file is duplicated to two
channels (`audio_io._decode`); stems are always stereo.

### 3.7 `GET /v1/jobs/{job}`

`200`, shape `status`; `404 unknown_job` if the job does not exist (never created, expired,
deleted, or the server restarted: jobs live in one process and do not survive it).

<!-- shape: status -->
| Field | Type | Meaning |
|---|---|---|
| `job` | string | the job id |
| `kind` | string | `separate`, `analyze` (1.1) or `prepare` (1.2) |
| `state` | string | section 4 |
| `stage` | string | short English text for display, e.g. `model 2/3 (mdx23c_drumsep_6stem)`; never parsed by the client |
| `progress` | number | 0.0..1.0 of the separation, coarse (steps per checkpoint run); `0` until `running`, `1` when `done`. A hint, not a promise |
| `queue_position` | integer or null | jobs ahead of this one; `0` when it runs or runs next; `null` in `uploading` and in the terminal states |
| `upload_offset` | integer | bytes received (as `HEAD .../upload`) |
| `audio_seconds` | number or null | length of the track from its header; `null` until `start` read it |
| `model_set` | string or null | as created; `null` for an analysis |
| `partial_analysis` | object or null | a prepare job (1.2) in `running` once its grid is in: the analysis `GET .../analysis` serves now (`complete` `false`, no events yet); `null` before that, in every other state and for the other kinds |
| `partial_analysis.bytes` | integer | size of that body |
| `partial_analysis.sha256` | string | SHA-256 of that body, also its `ETag` |
| `result` | object or null | only in `done` |
| `result.stem_names` | array of string or null | the set's four stem names in bus order (`Separation.stem_names`); `null` for an analysis |
| `result.files` | array or null | four entries, `n` = 1..4 in bus order; `null` for an analysis |
| `result.files[].n` | integer | the stem number in the download path |
| `result.files[].name` | string | the stem name; matches `^[a-z]{1,16}$` (`transport._STEM_NAME`) |
| `result.files[].bytes` | integer | size of the FLAC file |
| `result.files[].sha256` | string | SHA-256 of the FLAC file, also its `ETag` |
| `result.sample_rate` | integer or null | 44100; `null` for an analysis |
| `result.gain` | number or null | the common factor all stems were lowered by (`audio_io.lower_to_avoid_clipping`); `1.0` = unchanged; `null` for an analysis |
| `result.gpu_seconds` | number | wall time of the separation (as `Separation.gpu_seconds`), of the analysis, or of a whole prepare job from decoding to done |
| `result.gpu` | string | device name, `""` if unknown (`Separation.gpu`) |
| `result.residual_db` | number or null | mix vs sum of stems before lowering (`sumcheck.residual_db`); `null` when that is `-inf` (exact, or a silent mix), and for an analysis |
| `result.analysis` | object or null | an analysis (1.1) or a prepare job (1.2): the final document, `complete` `true`; `null` for a separation |
| `result.analysis.bytes` | integer | size of the body of `GET .../analysis` |
| `result.analysis.sha256` | string | SHA-256 of that body, also its `ETag` |
| `result.analysis.events` | integer | how many events it holds |
| `error` | object or null | only in `failed` and `cancelled` |
| `error.code` | string | a job error code (section 7.2) |
| `error.message` | string | English, for display; no file names, no token |
| `error.transient` | boolean | section 7 |
| `expires_at` | string or null | when the server deletes the job if nothing else happens: `uploading` → last chunk (or creation) + `upload_idle_seconds`; `queued`/`running` → `null`; terminal states → the moment the state was reached + `result_ttl_seconds` |

### 3.8 `GET /v1/jobs/{job}/stems/{n}`

`n` is 1, 2, 3 or 4 (anything else: `404 not_found`). Only in `done` and only for a separation or
a prepare job; otherwise `409 wrong_state`. The file is a 24-bit FLAC, 44100 Hz, stereo, written with
`lower_to_avoid_clipping` and `write_stem_24bit` as the local pipeline does: no stem exceeds full
scale.

Response headers: `Content-Type: audio/flac`, `Content-Length`, `Accept-Ranges: bytes`,
`ETag: "<sha256>"` (the file's `result.files[].sha256`, a strong validator),
`Content-Disposition: attachment; filename="<n> - <name>.flac"`.

Range (RFC 9110, single ranges only):
- `Range: bytes=<first>-<last>`, `bytes=<first>-` and `bytes=-<suffix>` MUST be supported. A
  `last` beyond the end is cut to the end. Answer `206` with
  `Content-Range: bytes <first>-<last>/<size>`.
- `first >= size`: `416 range_not_satisfiable` with `Content-Range: bytes */<size>`.
- Any other `Range` value (several ranges, another unit, malformed) is ignored: `200`, whole
  file.
- No `Range`: `200`, whole file.

The client fetches in pieces of at most `chunk_bytes` (`bytes=<first>-<first+chunk_bytes-1>`),
resumes after a broken connection from the bytes it has, and checks the whole file against
`sha256`. It MUST check `name` against `^[a-z]{1,16}$` itself before it uses it in a file name.

### 3.9 `DELETE /v1/jobs/{job}`

`204`, always, also for an unknown job (idempotent). Deletes the upload, the stems and the job.
A `queued` job is removed from the queue; a `running` job stops at the next checkpoint run
boundary. Until the worker has stopped, a `GET` may still show the job with `state` `cancelled`;
after that it is `404 unknown_job`. The client treats both as gone.

### 3.10 Analyze jobs and `GET /v1/jobs/{job}/analysis` (1.1)

An analysis is a job like a separation: `POST /v1/jobs` with `kind` `analyze`, the upload in
chunks, `start`, polling, `DELETE`. Idempotency-Key: `<sha256>:analyze`. What is uploaded:

- **the mix**: 1 or 2 channels, `stems` `null`. Beats come from the mix; the events from bands of
  the mix stand in for the stems, and their confidence is scaled by 0.7.
- **the four stems**: one file of 8 channels, each stem a stereo pair, in the order `stems`
  names them. The names come from `/v1/info` `model_sets[].stems`; each of the four roles needs
  exactly one: bass (`low` or `bass`), drums (`tops` or `drums`), music (`music` or `other`),
  vocals (`vocals`). Beats come from the sum of the stems. This is how a set that was separated
  earlier is analysed without separating it again.

The worker runs Beat This! (beats and downbeats), the A³ event rules and CUE-DETR (hot-cue
suggestions on phrase starts, snapped to the downbeats); `stage` reads `beats`, `features`,
`events`, `curves` (an analysis of stems only), `cues`. A failing cue model does not fail the job: `cues` is then empty and
`warnings` names the failure (the details stay in the server log). When the job is `done`,
`GET /v1/jobs/{job}/analysis` answers `200` with the result (`Content-Type: application/json;
charset=utf-8`, `ETag: "<result.analysis.sha256>"`).
Before `done`, or on a separation: `409 wrong_state`. Job errors are those of section 7.2; a
result that breaks the shape below is `broken_output`.

All times are seconds from the start of the uploaded audio; bars count from 0 at the first
downbeat. Every event starts and ends on a downbeat: `start` is `downbeats[start_bar]`, `end` is
`downbeats[end_bar]` (or the end of the last bar). Events are sorted by `start`; two events of
one kind never overlap. Tunes reads events with `confidence` >= 0.5.

An analysis of the four stems also carries `curves` (1.2): what each stem does on every beat of
`beats`, the measurements the event and choreography rules read. Beat `i` is the interval from
`beats[i]` to `beats[i+1]`; the last beat is closed by the median beat spacing. Numbers are
rounded to two decimals, `onsets` are integers. Signal processing, no model
(`analysis/curves.py`); pitch is YIN on the stem at about 11 kHz. About 14 bytes per beat and
stem: some 110 KB for an 8-minute set at 128 BPM. An analysis of the mix has `curves` `null`.

<!-- shape: analysis -->
| Field | Type | Meaning |
|---|---|---|
| `schema` | integer | `1` |
| `analyzer` | object | what made the result |
| `analyzer.name` | string | `a3-analyze` |
| `analyzer.version` | string | `1` |
| `analyzer.beats` | string | `beat-this` |
| `analyzer.events` | string | `a3-features-1` |
| `analyzer.cues` | string | `cue-detr@caca89a`: CUE-DETR at that weights revision |
| `tempo` | object | |
| `tempo.bpm` | number | 60 over the median beat interval; `0` without beats |
| `tempo.confidence` | number | 0..1: share of beat intervals within 5 % of the median |
| `beats` | array of number | beat times in seconds |
| `downbeats` | array of number | downbeat times in seconds |
| `events` | array | |
| `events[].kind` | string | `build-up`, `roll`, `drop` or `breakdown` |
| `events[].start` | number | seconds, on a downbeat |
| `events[].end` | number | seconds, on a downbeat |
| `events[].start_bar` | integer | 0-based bar |
| `events[].end_bar` | integer | first bar after the event |
| `events[].confidence` | number | 0..1, the formulas in `analysis/events.py` |
| `events[].evidence` | object | free-form: names to numbers or lists of numbers, for debugging; never read by client logic |
| `cues` | array | hot-cue suggestions (phrase starts), sorted by `time`, at most 16, at least 4 bars apart; empty when the cue model found none or failed. A reader MUST accept it absent |
| `cues[].time` | number | seconds, on a downbeat: `downbeats[bar]` |
| `cues[].bar` | integer | 0-based bar |
| `cues[].kind` | string | `cue` |
| `cues[].confidence` | number | 0..1, the cue model's own score (not scaled per track) |
| `curves` | object or null | per-beat curves of the stems (1.2): one sample per entry of `beats`, below; `null` without stems (an analysis of the mix, the grid document of a prepare job). A reader MUST accept it absent or `null` |
| `curves.beat_count` | integer | the number of `beats`; every array below has this many entries |
| `curves.stems` | array | the four stems in the order the job named them (`stems` of the upload, or the model set's) |
| `curves.stems[].name` | string | the stem's name, e.g. `low` |
| `curves.stems[].role` | string | `bass`, `drums`, `music` or `vocals` (section 3.10) |
| `curves.stems[].level_db` | array of number | mean power in dB; `-120` for silence. Relative, not dBFS: compare beats and stems of one track |
| `curves.stems[].onsets` | array of integer | attacks in the beat (from 25 ms before it to 25 ms before the next); two attacks closer than 35 ms count once |
| `curves.stems[].centroid_hz` | array of number | spectral centroid weighted by frame power (brightness), Hz; `0` for silence |
| `curves.stems[].flatness` | array of number | spectral flatness weighted by frame power, 0..1: near 0 for a tone, 0.5 and above for noise; `0` for silence |
| `curves.stems[].pitch_hz` | array of number or null | `music` and `vocals` only (`null` for the others): the dominant pitch in Hz, 50..1000, the median of the beat's voiced frames; `0` where under half of the beat is voiced (silence, noise, drums, chords without a common period) |
| `complete` | boolean | `true` for a finished analysis; `false` only for the grid of a prepare job that still runs (section 3.11): `events` is then empty, everything else final. A reader MUST take it absent as `true` |
| `warnings` | array of string | what went wrong without failing the analysis, e.g. `cues: <error>` when the cue model failed (then `cues` is empty, the rest stands); empty normally. A reader MUST accept it absent |

### 3.11 Prepare jobs: one upload, separation and analysis together (1.2)

A prepare job is what a track needs to be played in A³: its four stems, its grid (beats,
downbeats, tempo), its hot-cue suggestions and its 3D events, from **one** upload of the original.
The path is that of a separation: `POST /v1/jobs` with `kind` `prepare` and a `model_set`, the
upload in chunks, `start`, polling, the stems, `DELETE`. Idempotency-Key:
`<sha256>:prepare:<model_set>`.

- **Upload**: the original as it is, 1 or 2 channels, the formats and limits of a separation
  (`stems` is `null`). Nothing else is uploaded for this track.
- **Work**, in the one worker of section 4, on one GPU, two threads side by side:
  1. the **grid thread**: Beat This! (beats, downbeats, tempo) and CUE-DETR (cues) on the
     original, as an analysis of the mix does (section 3.10), but without events;
  2. the **separation**, as a `separate` job of the same `model_set` (same stems, same files,
     same `gain`), then the stems are written;
  3. when both are through: the A³ event rules and the per-beat `curves` on the **separated
     stems** (the stems as written, after `gain`) on the grid of step 1. These are events from
     stems: full confidence, not the 0.7 of a mix analysis.
- **Partial result**: as soon as the grid thread is through, the status carries
  `partial_analysis` (`bytes`, `sha256`) and `GET /v1/jobs/{job}/analysis` serves the grid
  document: the `analysis` shape with `complete` `false`, `events` `[]` and `curves` `null`;
  `tempo`, `beats`,
  `downbeats`, `cues` and `warnings` are final (the final document repeats them unchanged). The
  separation usually still runs then (`stage` shows its model).
- **Final result**, in `done`: `result` carries everything of a separation (`stem_names`,
  `files`, `sample_rate`, `gain`, `residual_db`) and `result.analysis` describes the final
  document (`complete` `true`, `events` and `curves` filled); `partial_analysis` is `null`
  again. The stems are
  downloaded as in section 3.8, the final document from `GET .../analysis`.
- **`GET .../analysis`** on a prepare job: `200` with the grid document while `running` once
  `partial_analysis` is set, `200` with the final document in `done`, `409 wrong_state` otherwise.
  The `ETag` is the SHA-256 of the body served. A client that polled `partial_analysis` and gets
  another `ETag` got the final document (the job reached `done` in between): `complete` says
  which, both are valid.
- **`stage`**, for display only: `decoding`, the separation's stages (`model 1/3 (...)`),
  `writing stems`, `events`. `progress` is the separation's, scaled to 0..0.9; `writing stems` is
  0.9, `events` 0.95, `done` 1.
- **Failures**: one job, one outcome. A failing separation fails the job (section 7.2 codes, as a
  separation). A failing beat tracker fails the job at once, without waiting for the separation
  (the separation stops at its next model, as after a `DELETE`); its code is that of section 7.2
  (`gpu_out_of_memory`, `weights_download_failed`, `internal`). A failing cue model costs only the
  cues (`cues` `[]`, a line in `warnings`), as in section 3.10. A failed job keeps nothing: an
  `analysis` already fetched stays valid for the client, but `GET .../analysis` is then
  `409 wrong_state`. A result that breaks the `analysis` shape is `broken_output`.
- **Timeout**: `job_timeout_seconds` counts the whole job, separation and analysis.
- **Discovery**: a server of API 1.2 or later with an analyzer (`analyzers` not empty in
  `/v1/info`) takes prepare jobs; without one, `POST /v1/jobs` answers `400 bad_request`.

Cost, compared with 1.1 (a `separate` job, then an `analyze` job of the four stems as an
8-channel upload): the GPU container is the same and is held from the first chunk to the last
download, so its cost is wall time. A prepare job saves the second upload (four stereo stems,
about four times the original's bytes, received while the GPU container runs), the second
decode, and the second Beat This!/CUE-DETR pass; the grid thread runs inside the separation's
time, and the events and curves add the CPU time of the feature code (about 6 s for the
events and 12 s for the curves of an 8-minute set; the curves measured at 3 s for 2 minutes of
four 44.1 kHz stems on a laptop CPU). Per track: about `T_separation + 18 s` instead of `T_separation + T_upload_of_stems + T_analysis`.
None of these figures is measured on Modal yet (`cost_hint.measured` stays `false`); GPU memory
for the two models beside the separation is about 1 GB, inside the 24 GB of an A10 or L4, also
unmeasured.

## 4. Job states

<!-- states -->
The state is one of `uploading`, `queued`, `running`, `done`, `failed`, `cancelled`.

```
uploading --start--> queued --> running --> done
    |                  |           |------> failed
    |                  +-----------+------> cancelled (DELETE)
    +--(idle upload_idle_seconds, DELETE)--> deleted (404)
done / failed / cancelled --(result_ttl_seconds, DELETE)--> deleted (404)
```

- One GPU worker per server process: jobs run one at a time, in the order of their `start`.
  More GPUs are more servers. A prepare job runs its grid thread beside its separation inside
  that one worker's turn (section 3.11); it never runs beside another job.
- No new states for a prepare job: its partial result is a field of `running`
  (`partial_analysis`).
- `failed` always carries `error`; `cancelled` carries `error.code` `cancelled`; `done` carries
  `result`; no other state carries either.

## 5. Formats and naming

- **Upload**: the track file as it is (FLAC, WAV, AIFF; mono or stereo; any sample rate
  libsndfile reads; float WAV allowed). The client does not re-encode: the bytes it hashes are
  the bytes the server checks. The server decodes with `transport.decode_upload` (soundfile).
- **Analysis upload** (1.1): the mix as above, or the four stems as one file of 8 channels in
  the same formats (section 3.10).
- **Prepare upload** (1.2): the original, as for a separation (section 3.11).
- **Stems**: four 24-bit FLAC files, 44100 Hz, stereo, in the bus order of the set's stem names.
  The download file name is `"<n> - <name>.flac"` (e.g. `1 - low.flac`).
- Stem names per set come from the registry: sets of type `SpatialSet` use
  `low, tops, music, vocals` (`naming.SPACE4_NAMES`); `AveragedSet` and `SpecialistSet` use
  `drums, bass, other, vocals` (`naming.STEM_NAMES`). `/v1/info` is the source the client reads.

## 6. Idempotency

- `Idempotency-Key: <sha256>:<model_set>` on `POST /v1/jobs`, where both parts are the body's
  values (`<sha256>:analyze` for an analysis, `<sha256>:prepare:<model_set>` for a prepare
  job). Missing, or not equal to the body's values:
  `400 bad_request`.
- While a job with that key exists and is `uploading`, `queued`, `running` or `done`, the same
  request returns that job with `200` (a client that lost the `201` does not pay twice; a track
  separated within `result_ttl_seconds` is downloaded again without a new run).
- Same key, but a different `bytes`, `format` or `stems`: `409 wrong_state`.
- A job in `failed` or `cancelled` does not hold its key: the same request creates a new job
  (`201`).
- `PUT` of a chunk that already arrived is accepted and ignored (section 3.4, rule 5). `start` on
  a started job returns its status (section 3.6). `DELETE` is always `204`.

## 7. Errors

Every error response except to `HEAD` has the body:

<!-- shape: error -->
| Field | Type | Meaning |
|---|---|---|
| `error` | object | |
| `error.code` | string | a code from section 7.1 |
| `error.message` | string | English, for display and logs; no file names, no token |
| `error.transient` | boolean | see below |

`transient` has the meaning of `SeparatorError.transient` (`separator.py`): `true` = trying the
separation again may succeed, `false` = it will not; show the message and stop. The *client
action* column says what "again" means for each code. Retries follow
`pipeline.separate_with_retries`: at most 3 attempts in all, waiting 1 s after the first failure
and 2 s after the second; a `Retry-After` header (whole seconds) replaces the wait when it is
longer. A code the client does not know is handled by `transient` alone.

### 7.1 HTTP errors

<!-- codes: http -->
| HTTP | code | transient | when | client action |
|---|---|---|---|---|
| 400 | `bad_request` | no | malformed JSON, missing or wrong field, bad `Content-Range`, bad `Idempotency-Key`, wrong `Content-Type` | stop (a client bug) |
| 401 | `unauthorized` | no | token missing or wrong | stop; "the server rejected the token" |
| 404 | `not_found` | no | path not in section 3, or stem `n` not 1..4 | stop (a client or version bug) |
| 404 | `unknown_job` | yes | job expired, deleted, or the server restarted | create a new job, once |
| 405 | `method_not_allowed` | no | a listed path with another method; `Allow` header lists the right ones | stop |
| 409 | `wrong_state` | no | e.g. `start` before all bytes, upload after `start`, stems before `done`, same key with another body | stop |
| 409 | `offset_mismatch` | yes | chunk does not start at `Upload-Offset` | continue at the returned `Upload-Offset` |
| 409 | `checksum_mismatch` | yes | size or SHA-256 at `start` differ from the job's; the job is deleted | create a new job and upload again, once |
| 413 | `too_large` | no | `bytes` above `max_upload_bytes`, a chunk above `chunk_bytes`, a JSON body above 64 KiB | stop |
| 415 | `unsupported_format` | no | not FLAC/WAV/AIFF, not the declared `format`, not 1 or 2 channels, no audio | stop |
| 416 | `range_not_satisfiable` | no | `Range` starts at or after the end of the stem | restart the download from 0 |
| 422 | `too_long` | no | longer than `max_seconds` | stop |
| 422 | `unknown_model_set` | no | `model_set` not in `/v1/info` | stop; refresh the set list |
| 429 | `busy` | yes | `max_queued_jobs` reached; `Retry-After` | retry the same request |
| 500 | `internal` | yes | unexpected exception (logged without file names) | retry the same request |
| 503 | `warming_up` | yes | the server is starting and takes no jobs yet; `Retry-After` | retry the same request |
| 507 | `no_space` | yes | no disk for uploads or results | retry the same request |

### 7.2 Job errors (in a `failed` or `cancelled` status)

<!-- codes: job -->
| code | transient | when |
|---|---|---|
| `weights_download_failed` | yes | a weights file could not be fetched or its SHA-256 differs (`runner.download_missing`) |
| `gpu_out_of_memory` | no | the device ran out of memory for this track |
| `undecodable` | no | the header was fine but decoding the audio failed |
| `broken_output` | no | NaN or infinite samples in the result (`transport._reject_non_finite`) |
| `stems_out_of_range` | no | `lower_to_avoid_clipping` could not bring the stems under full scale |
| `separation_timeout` | yes | the run took longer than `job_timeout_seconds` |
| `separation_failed` | either | any other `SeparatorError`; `transient` is the exception's own flag |
| `internal` | yes | an unexpected exception in the worker |
| `cancelled` | no | `DELETE` while queued or running (state `cancelled`) |

A transient job error means: a new job for the same track may succeed. The client creates one
(the old job no longer holds the key), within the 3-attempt rule.

## 8. Timeouts and limits

- Server: a separation (and a whole prepare job) stops after `job_timeout_seconds` (1800, as `modal_app.separate`'s
  `timeout=1800`); an `uploading` job without a chunk for `upload_idle_seconds` (600) is deleted;
  a terminal job is deleted `result_ttl_seconds` (3600) after it got there, or at `DELETE`.
  A weights download read that stalls 60 s fails (`runner.DOWNLOAD_TIMEOUT_SECONDS`).
- Client (recommended, not checked by the server): 30 s to connect, 120 s per request; poll
  `GET /v1/jobs/{job}` every 2 s while `running`, every 5 s while `queued`; give up (and
  `DELETE`) after 45 min without a terminal state.
- Sizes: chunks and download pieces of `chunk_bytes` (32 MiB) keep every request short and under
  common proxy body limits; a 20-minute stereo track is 150-220 MB as FLAC and 317 MB as 24-bit
  WAV, under `max_upload_bytes` (512 MiB).

## 9. Versioning

- The **API version** is the contract, not the image version. The major version is in the path
  (`/v1/`), the minor in `/v1/info` `api.minor`.
- **Minor** (compatible): a new model set, a new field, a new endpoint, a new error code, a new
  optional header. Clients ignore what they do not know.
- **Major** (new path `/v2/`): renaming or removing a model set, changing the stem names of an
  existing set, removing a field or changing its meaning or type, a new job state, a change to the
  rules of sections 3-6. The image then serves `/v1/` beside `/v2/` for at least one A³ release.
- Client rule: it accepts a server with `api.major == 1` and `api.minor >= M`, where `M` is the
  minor it was built for; otherwise it refuses before uploading and names the image version it
  needs.
- The client records `image.version` and `image.revision` as the separator version of a set.

## 10. Not in v1 (deliberately)

- Weights warm-up over HTTP (`POST /v1/warm`): the image's `a3sep-warm` command does it; an
  endpoint can come as a minor version.
- Progress pushed to the client (SSE, WebSockets, callbacks): the client polls.
- More than one track per job, batch jobs, a job list endpoint.
- Formats other than FLAC/WAV/AIFF for upload (MP3 and the rest stay refused, as
  `audio_io.REFUSED_AUDIO_SUFFIXES`); stem formats other than 24-bit FLAC (no WAV, no float32
  blob as `transport.encode_result`).
- Tracks above `max_seconds` (the CLI's `--allow-long` has no API counterpart).
- More than one token, users, quotas, prices or billing.
- Conditional requests (`If-None-Match`, `If-Range`) and multi-range downloads: the client
  checks the SHA-256 instead.
- Uploading your own models or model sets through the API (a server operator adds them to the
  registry in the image).
- Persistence across a server restart: jobs live in one process; a restart is `unknown_job`.

## 11. The fixtures

Each file in `api-v1/examples/` is one exchange, or (`transcript.json`) an ordered list of them
under `exchanges` with the `api` version beside it. An exchange:

```
{"description": "...",
 "request":  {"method": "PUT", "path": "/v1/...", "headers": {...},
              "shape": "<name>", "json": {...}          (a JSON body)
           or "binary": {"bytes": <n>, "note": "..."}},  (a raw body, described, not included)
 "response": {"status": <int, or null when the connection broke>, "headers": {...},
              "shape": "<name>", "json": {...}  or  "binary": {...},  "note": "..."}}
```

- No `json` and no `binary`: no body. `shape` names a table of this document
  (`<!-- shape: ... -->`).
- Only headers that matter to the contract are listed; `Content-Length` of JSON bodies,
  `Date`, `Server` and the like are left out.
- Tokens are `Bearer PLACEHOLDER-...`. Hashes are SHA-256 of fixed labels, not of real audio;
  job ids are made the same way. Times start at `2026-11-30T20:00:00Z`.
- Names: `error-<code>.json` for each HTTP error code, `status-<state>.json`,
  `status-failed-<code>.json` for each job error code, the rest by endpoint.

## 12. Notes

### 12.1 Where Plan 13.6 section A and the code disagree (decided for the code)

1. **Retry waits.** The plan says 3 attempts at 1-2-4 s. `pipeline.separate_with_retries`
   makes 3 attempts and waits `2 ** attempt` s between them: 1 s, then 2 s. Section 7 follows
   the code.
2. **Input sample rate.** The plan accepts 44.1 kHz only (`415` otherwise, `limits.sample_rates`
   `[44100]`). The code resamples any rate to 44100 (`modal_app.separate` via
   `runner.resample`); the local pipeline does not refuse other rates either. v1 accepts any
   rate and reports `limits.output_sample_rate` instead of `limits.sample_rates`.
3. **Licence per set.** The plan has one `licence` string per set. The code has
   `ModelSpec.licence` per model and no set-level text; `/v1/info` lists `models[]` with each
   model's name and licence verbatim, and the client builds its disclaimer from them.
4. **`residual_db` can be `-inf`** (`sumcheck.residual_db`, exact or silent mix), which JSON
   cannot carry: it is `null` then.
5. **Upload container formats.** The plan names FLAC/WAV/AIFF. The code accepts the header
   formats `WAV`, `WAVEX`, `RF64`, `FLAC`, `AIFF` (`audio_io.ACCEPTED_HEADER_FORMATS`); all
   three WAV variants are `wav` here.
6. **Mono.** The plan says "mono or stereo" without saying what comes out. The code duplicates
   mono to two channels on read (`audio_io._decode`), so stems are always stereo.
7. **`msst_commit`** is the full 40-digit `registry.MSST_COMMIT`, not the shortened form of the
   plan's example.
8. **`transient`** keeps `SeparatorError`'s meaning ("trying again may succeed"). For
   `unknown_job` and `checksum_mismatch` repeating the same request cannot succeed; the plan's
   own client behaviour (a new job, once) is written down per code in 7.1.

### 12.2 Refinements beyond the plan (no code to follow yet)

- Error codes added so every case has one: `not_found`, `method_not_allowed`,
  `offset_mismatch`, `range_not_satisfiable`; job codes `undecodable`, `separation_timeout`,
  `internal`.
- `POST .../start` answers with the full status body (plan: `{"state":"queued"}`) and is
  idempotent; `POST /v1/jobs` answers with `upload_offset` and `Location` as well.
- Failed and cancelled jobs release their idempotency key.
- `HEAD` errors carry no body (HTTP forbids one).
- `503 warming_up` covers the server's own start-up only; a job whose weights are missing
  downloads them while `running` (stage text says so), as `modal_app.separate` does today.
- `limits` gains `channels`, `upload_idle_seconds`, `job_timeout_seconds`,
  `max_queued_jobs`; the status gains `upload_offset`.
- `POST /v1/warm` (plan section B) is left out of v1 (section 10).

## 13. Changes

### 1.2 (2026-12-21)

- `curves` in `analysis` (section 3.10): per-beat level, onsets, brightness, flatness and, for
  `music` and `vocals`, pitch of each stem; `null` in the grid document and in an analysis of the
  mix. `stage` `curves` in an analyze job of stems. Added to 1.2 before it was released, so
  1.2 stays the minor (nothing of 1.2 was deployed to clients that would miss it).
- The prepare job (section 3.11): `kind` `prepare` in `create_job_request`, `job` and `status`;
  Idempotency-Key `<sha256>:prepare:<model_set>`; `partial_analysis` in `status`; `complete` in
  `analysis`; `GET .../analysis` answers a running prepare job once its grid is in; stems of a
  prepare job download as those of a separation. `transcript-prepare.json` among the fixtures.
- Old clients are not supported beside it (decided 2026-12-21: files and clients of 1.1 are
  discarded); 1.2 stays a minor version only because everything it adds is an addition. A client
  built for 1.2 refuses a 1.1 server by the rule of section 9.

### 1.1 (2026-12-17)

- The analyze job (section 3.10): `kind` and `stems` in `create_job_request`; `kind` in `job` and
  `status`; `result.analysis` in `status`; `analyzers` in `info`; the endpoint
  `GET /v1/jobs/{job}/analysis` with shape `analysis`; `transcript-analyze.json` and
  `analysis.json` among the fixtures.
- For an analysis, `model_set` and the separation-only fields of `result` are `null`. A 1.0
  client never creates an analysis, so it never sees them `null`.
- A 1.0 client sends no `kind` and no `stems` and gets a separation, as before.
- 2026-12-18, before 1.1 shipped: `cues` filled by CUE-DETR, `analyzer.cues` and
  `analyzers[].cues` name it, `warnings` added to `analysis`.
