# A³ stem separation service

`a3sep-serve` answers the HTTP API in [`api-v1.md`](api-v1.md); A³ Tunes is its client. This
folder also holds the container image that runs it on any GPU host.

| File | What it is |
|---|---|
| `Containerfile` | the image recipe (podman and docker) |
| `requirements.in` / `requirements.lock` | the image's packages; the lock pins and hashes all of them |
| `base-image.ref` | the base image, pinned by digest |
| `build.sh` | builds the image; `--check` lints without a container engine |
| `smoke.sh`, `smoke_client.py` | CPU smoke test of a built image |
| `lock.sh`, `resolve-base.sh` | refresh the lock and the base digest (need network) |
| `healthcheck.py` | the image's `HEALTHCHECK` |

## Run the image

> **Status (2026-12-01):** built and smoke-tested **on CPU only** (podman, rootless). The GPU
> path, the `docker run` lines below with `--gpus all`, a real separation and TLS through a
> proxy are **untested** until the first run on a GPU host (Plan 13 task 13.6g).

What the host needs: an NVIDIA GPU with a driver for CUDA 13.0 (R580 or newer, not yet
verified), the NVIDIA container toolkit, docker or podman, 16 GB RAM and about 20 GB of disk
(image, weights, uploads). The image holds no model weights: their licences do not allow us to
redistribute them, so the server downloads them from their original hosts into `/weights`.

```
VERSION=03.4                                  # the image version you run; never `latest` in a recipe
TOKEN=$(openssl rand -hex 32); echo "$TOKEN"  # paste into Tunes: Settings, SEPARATION
docker volume create a3sep-weights
docker run -d --name a3sep --restart unless-stopped --gpus all \
  -p 127.0.0.1:8000:8000 -v a3sep-weights:/weights -v a3sep-data:/data \
  -e A3SEP_TOKEN="$TOKEN" ghcr.io/a3-audio/a3-stem-separator:$VERSION
docker exec a3sep a3sep-warm --set space4     # fetch the weights once, on CPU, before the first job
```

- **Token**: only through the environment (`A3SEP_TOKEN`), never on the command line of the
  server. To keep it out of your shell history, put `A3SEP_TOKEN=...` into a file readable only
  by you and pass `--env-file that-file` instead of `-e`. Without a token the server refuses to
  start.
- **Port**: the server listens on 8000 inside the container. `-p 127.0.0.1:8000:8000` keeps it
  on the host's loopback; publish it to the world only through a TLS proxy.
- **TLS**: the image speaks plain HTTP. Put a reverse proxy with a certificate in front, e.g.
  Caddy, with only 80/443 open:

  ```
  sep.example.org {
      request_body { max_size 40MB }
      reverse_proxy 127.0.0.1:8000
  }
  ```

  Tunes accepts plain `http://` only to localhost and private (RFC 1918) addresses.
- **Volumes**: `/weights` (model weights, keep it: GBs, downloaded once) and `/data` (uploads and
  stems, deleted after an hour). The server runs as uid 10001; a host folder mounted instead of
  a named volume must be writable by that uid.
- **A GPU in your own PC** works the same; Tunes then points at `http://127.0.0.1:8000`.
- **podman**: the same line with `--device nvidia.com/gpu=all` instead of `--gpus all` (CDI).
- **Health**: `GET /v1/health` needs no token (for load balancers); the image's own
  `HEALTHCHECK` asks `/v1/info` with the container's token.
- **CPU**: `-e A3SEP_DEVICE=cpu` runs without a GPU. It exists for tests; a separation is many
  times slower.

Settings by environment: `A3SEP_TOKEN` (required), `A3SEP_DEVICE` (`auto`, `cuda`, `cpu`),
`A3SEP_MAX_QUEUED_JOBS`, `A3SEP_PORT`, `A3SEP_WEIGHTS_DIR` (`/weights`), `A3SEP_DATA_DIR` (`/data`).
`A3SEP_IMAGE_VERSION` and `A3SEP_IMAGE_REVISION` are set by the build and reported in `/v1/info`.

## Build and test the image

```
service/build.sh --check            # lint: no container engine needed
service/build.sh 03.4               # build ghcr.io/a3-audio/a3-stem-separator:03.4
service/smoke.sh ghcr.io/a3-audio/a3-stem-separator:03.4 03.4
```

podman stages layers in `$TMPDIR` (default `/var/tmp`): point it at a disk with 15 GB free.
If podman's storage sits on a file system that cannot keep file ownership (NTFS/fuseblk), every
file in the image looks root-owned and the server cannot write `/data`; smoke-test such a
machine with `A3SEP_SMOKE_RUN_ARGS="--tmpfs /data:rw,mode=1777 --tmpfs /weights:rw,mode=1777"`.
A `v*` tag publishes the image through `.github/workflows/image.yml`.

To change a package, edit `requirements.in` (and `modal_app.py`'s list the same way: a test
keeps them equal), then run `service/lock.sh`. To move the base image, run
`service/resolve-base.sh` and copy the new reference into the `Containerfile`'s `BASE_IMAGE`
default (a test keeps the two equal).
