# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""a3sep-serve (the HTTP service) and a3sep-warm (fetch weights before the first job).

The token comes from the environment only: a command-line argument would show in `ps`.
"""
import argparse
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, TextIO

from stemseparator.analysis.local import LocalAnalyzer
from stemseparator.local_separator import DEVICE_KINDS, LocalSeparator
from stemseparator.remote import runner
from stemseparator.remote.registry import DEFAULT_MODEL_SET, MODEL_SETS, MODELS, WEIGHTS_DIR
from stemseparator.separator import SeparatorUnavailable
from stemseparator.service.http import ServiceApp, ServiceServer, make_server
from stemseparator.service.info import build_info, image_from_environment
from stemseparator.service.jobs import JobStore, Limits, remove_stale_roots

log = logging.getLogger("stemseparator.service")

TOKEN_ENV = "A3SEP_TOKEN"
BIND_ENV = "A3SEP_BIND"
PORT_ENV = "A3SEP_PORT"
ALLOW_NO_TOKEN_ENV = "A3SEP_ALLOW_NO_TOKEN"
DATA_DIR_ENV = "A3SEP_DATA_DIR"
DEVICE_ENV = "A3SEP_DEVICE"
MAX_QUEUED_ENV = "A3SEP_MAX_QUEUED_JOBS"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_DATA_DIR = "/data"
LOOPBACK = "127.0.0.1"
MAX_TOKEN_LENGTH = 256
# Expired jobs are also dropped on every request; this frees disk when nobody asks.
SWEEP_SECONDS = 15.0


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class ServeConfig:
    host: str
    port: int
    token: str | None
    data_dir: Path
    weights_dir: Path
    device: str
    limits: Limits


def valid_token(token: str) -> bool:
    """API v1 section 2: 1..256 visible ASCII characters."""
    return 0 < len(token) <= MAX_TOKEN_LENGTH and all(0x21 <= ord(c) <= 0x7E for c in token)


def _integer(text: str, name: str, minimum: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, not {text!r}") from None
    if value < minimum:
        raise ConfigError(f"{name} must be at least {minimum}")
    return value


def _serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="a3sep-serve", description="A³ stem separation service, HTTP API v1. "
        f"The bearer token is read from {TOKEN_ENV}.")
    parser.add_argument("--host", help=f"address to bind (env {BIND_ENV}, default {DEFAULT_HOST})")
    parser.add_argument("--port", help=f"port (env {PORT_ENV}, default {DEFAULT_PORT})")
    parser.add_argument("--data-dir", help=f"uploads and stems (env {DATA_DIR_ENV}, "
                                           f"default {DEFAULT_DATA_DIR})")
    parser.add_argument("--weights-dir", help=f"model weights (env {runner.WEIGHTS_DIR_ENV}, "
                                              f"default {WEIGHTS_DIR})")
    parser.add_argument("--device", help=f"{', '.join(DEVICE_KINDS)} (env {DEVICE_ENV}, "
                                         "default auto)")
    parser.add_argument("--max-queued-jobs", help=f"queued jobs before 429 busy "
                                                  f"(env {MAX_QUEUED_ENV}, default "
                                                  f"{Limits().max_queued_jobs})")
    return parser


def _token(environ: Mapping[str, str], host: str) -> str | None:
    token = environ.get(TOKEN_ENV) or None
    if token is not None:
        if not valid_token(token):
            raise ConfigError(f"{TOKEN_ENV} must be 1 to {MAX_TOKEN_LENGTH} visible ASCII "
                              "characters")
        return token
    if environ.get(ALLOW_NO_TOKEN_ENV) == "1" and host == LOOPBACK:
        return None
    raise ConfigError(f"{TOKEN_ENV} is not set: the server does not start without a token "
                      f"(a test on this machine only: {BIND_ENV}={LOOPBACK} and "
                      f"{ALLOW_NO_TOKEN_ENV}=1)")


def serve_config(argv: list[str], environ: Mapping[str, str]) -> ServeConfig:
    args = _serve_parser().parse_args(argv)
    host = args.host or environ.get(BIND_ENV) or DEFAULT_HOST
    token = _token(environ, host)
    port = _integer(args.port or environ.get(PORT_ENV) or str(DEFAULT_PORT), "the port", 0)
    device = args.device or environ.get(DEVICE_ENV) or "auto"
    if device not in DEVICE_KINDS:
        raise ConfigError(f"the device must be one of {', '.join(DEVICE_KINDS)}, not {device!r}")
    queued = _integer(args.max_queued_jobs or environ.get(MAX_QUEUED_ENV)
                      or str(Limits().max_queued_jobs), "the queue limit", 0)
    return ServeConfig(
        host=host, port=port, token=token,
        data_dir=Path(args.data_dir or environ.get(DATA_DIR_ENV) or DEFAULT_DATA_DIR),
        weights_dir=Path(args.weights_dir or environ.get(runner.WEIGHTS_DIR_ENV) or WEIGHTS_DIR),
        device=device, limits=Limits(max_queued_jobs=queued))


def _warm_up(separator, store: JobStore) -> None:
    try:
        separator.preflight()
    except SeparatorUnavailable as error:
        # Stays at 503 warming_up: health answers, and the operator reads why in the log.
        log.error("the separator is not available: %s", error)
        return
    store.mark_ready()
    log.info("ready")


def _sweep_forever(store: JobStore, stop: threading.Event) -> None:
    while not stop.wait(SWEEP_SECONDS):
        store.sweep()


def build_server(config: ServeConfig, separator,
                 analyzer=None) -> tuple[ServiceServer, JobStore]:
    # runner reads the weights folder from the environment at each call.
    os.environ[runner.WEIGHTS_DIR_ENV] = str(config.weights_dir)
    remove_stale_roots(config.data_dir)
    store = JobStore(config.data_dir, separator, config.limits, analyzer=analyzer)
    image = image_from_environment()
    app = ServiceApp(store, lambda: build_info(config.limits, image, separator.device_info()),
                     config.token, config.limits)
    return make_server(app, config.host, config.port), store


def serve(config: ServeConfig, separator=None,
          on_listening: Callable[[ServiceServer], None] | None = None, analyzer=None) -> None:
    separator = separator or LocalSeparator(config.device)
    analyzer = analyzer or LocalAnalyzer(config.device)
    server, store = build_server(config, separator, analyzer)
    stop = threading.Event()
    store.start_worker()
    threading.Thread(target=_warm_up, args=(separator, store), daemon=True).start()
    threading.Thread(target=_sweep_forever, args=(store, stop), daemon=True).start()
    log.info("serving API v1 on %s:%d", config.host, server.server_address[1])
    if on_listening is not None:
        on_listening(server)
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
        store.close()


def _stop_on_sigterm(server_holder: list) -> None:
    def handler(signum, frame):
        if server_holder:
            threading.Thread(target=server_holder[0].shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, handler)


def serve_main(argv: list[str], environ: Mapping[str, str]) -> int:
    try:
        config = serve_config(argv, environ)
    except ConfigError as error:
        print(f"a3sep-serve: {error}", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    holder: list = []
    _stop_on_sigterm(holder)
    try:
        serve(config, on_listening=holder.append)
    except KeyboardInterrupt:
        pass
    return 0


def serve_entry() -> None:
    sys.exit(serve_main(sys.argv[1:], os.environ))


# -- a3sep-warm

def _warm_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="a3sep-warm", description="Download the weights of model sets into the weights "
        "folder, so the first job does not pay GPU time for it.")
    parser.add_argument("--set", action="append", dest="sets", metavar="NAME",
                        help=f"a model set (repeatable; default {DEFAULT_MODEL_SET})")
    parser.add_argument("--all", action="store_true", help="every model set of the registry")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    parser.add_argument("--weights-dir",
                        help=f"env {runner.WEIGHTS_DIR_ENV}, default {WEIGHTS_DIR}")
    return parser


def _chosen_models(sets: list[str]) -> list[str]:
    unknown = [name for name in sets if name not in MODEL_SETS]
    if unknown:
        raise ConfigError(f"unknown model set '{unknown[0]}' (known: {', '.join(MODEL_SETS)})")
    return list(dict.fromkeys(model for name in sets for model in MODEL_SETS[name].models))


def _list_files(models: list[str], out: TextIO) -> None:
    missing = 0
    for model in models:
        for url, path in runner.weights_files(MODELS[model]):
            present = path.is_file()
            missing += not present
            print(f"{'present' if present else 'fetch  '}  {model}  {url} -> {path}", file=out)
    print(f"{missing} file(s) to fetch", file=out)


def warm_main(argv: list[str], environ: Mapping[str, str],
              download: Callable = runner.download_missing, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    args = _warm_parser().parse_args(argv)
    try:
        sets = list(MODEL_SETS) if args.all else (args.sets or [DEFAULT_MODEL_SET])
        models = _chosen_models(sets)
    except ConfigError as error:
        print(f"a3sep-warm: {error}", file=sys.stderr)
        return 2
    weights_dir = args.weights_dir or environ.get(runner.WEIGHTS_DIR_ENV) or WEIGHTS_DIR
    os.environ[runner.WEIGHTS_DIR_ENV] = str(weights_dir)
    if args.dry_run:
        _list_files(models, out)
        return 0
    for model in models:
        started = time.monotonic()
        try:
            fetched = download(MODELS[model])
        except Exception as error:
            print(f"a3sep-warm: {model}: download failed: {error}", file=sys.stderr)
            return 1
        state = f"fetched in {time.monotonic() - started:.0f} s" if fetched else "present"
        print(f"{model}: {state}", file=out)
    return 0


def warm_entry() -> None:
    sys.exit(warm_main(sys.argv[1:], os.environ))
