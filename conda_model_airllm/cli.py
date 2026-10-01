"""``conda-model-airllm run <prefix> <weights> <prompt>``: the runtime's hand-off into AirLLM.

This console script is the only contract between the base runtime (``dispatch._run_airllm``) and
this adapter. One process does the whole run:

1. Take the derived dir's split lock and ensure this environment's reference token.
2. If the split is complete, release the lock. Otherwise clear partial output, run the disk
   preflight, show the split notice, and construct the model (which splits, then loads) before
   writing ``.complete`` and releasing the lock.
3. Load the model if step 2 did not, then generate.

Releasing the lock before generating is safe: ``gc.sweep_derived`` skips any derived dir whose
``.ref`` has more than one link, and this environment holds one.

One ``StatusLine`` covers the run: ``starting AirLLM…`` is drawn before torch is imported, then
``waiting for another run…`` if the lock is contended, the split notice, and the driver's phases.
Expected failures print ``<prefix>: <message>`` and exit 1; anything raised by AirLLM or torch keeps
its traceback, after the line is erased.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from conda_model_runtime.dispatch import MSG_PREFIX_ENV, verbose_enabled
from conda_model_runtime.ensure import load_pointer
from conda_model_runtime.exceptions import (
    InsufficientDiskSpaceError,
    PointerValidationError,
)
from conda_model_runtime.progress import StatusLine

from . import driver, layer_shards
from .exceptions import LayerShardError

# The runtime sets MSG_PREFIX_ENV to the verb the user typed (`cm` or `conda model`).
DEFAULT_MSG_PREFIX = "conda model"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="conda-model-airllm",
        description="Run an installed AirLLM conda model (invoked by `cm run` / `conda model run`).",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    run = commands.add_parser(
        "run", help="generate one completion with AirLLM's layer streaming"
    )
    run.add_argument("prefix", help="the environment prefix the model is installed in")
    run.add_argument(
        "weights",
        help="the model's verified weights directory (holds conda-model.json)",
    )
    run.add_argument("prompt", help="the prompt to complete")
    return parser


def _read_pointer(weights: str) -> dict:
    path = os.path.join(weights, "conda-model.json")
    try:
        return load_pointer(path)
    except OSError as exc:
        raise PointerValidationError(
            f"could not read the model pointer {path}: {exc}"
        ) from exc


def run(prefix: str, weights: str, prompt: str) -> int:
    """Generate one completion for ``prompt`` and print it on stdout. Returns the exit status."""
    msg_prefix = os.environ.get(MSG_PREFIX_ENV) or DEFAULT_MSG_PREFIX
    verbose = verbose_enabled()
    try:
        pointer = _read_pointer(weights)
    except PointerValidationError as exc:
        print(f"{msg_prefix}: {exc}", file=sys.stderr)
        return 1

    line = StatusLine(pointer["model_id"], sys.stderr, enabled=not verbose)
    started = time.monotonic()
    line.set("starting AirLLM…", since=started, force=True)
    line.start()
    out = sys.stdout

    def notify(message: str) -> None:
        line.note(f"{msg_prefix}: {message}")

    def waiting() -> None:
        line.set("waiting for another run…", since=time.monotonic(), force=True)

    try:
        version = layer_shards.installed_airllm_version()
        driver.prepare_environment(verbose)
        progress = driver.Progress(line, started)
        model = device = None
        with driver.engine_output(verbose):
            with layer_shards.prepared(
                prefix,
                weights,
                pointer,
                version,
                layer_shards.persister_format(sys.platform),
                notify,
                waiting,
            ) as (shards, needs_split):
                if needs_split:
                    model, device = driver.load(
                        weights, shards, progress, verbose, split=True
                    )
            if model is None:
                model, device = driver.load(
                    weights, shards, progress, verbose, split=False
                )
            completion = driver.generate(
                model, device, weights, prompt, progress, verbose
            )
        progress.finish()
    except (
        PointerValidationError,
        LayerShardError,
        InsufficientDiskSpaceError,
    ) as exc:
        line.clear()
        print(f"{msg_prefix}: {exc}", file=sys.stderr)
        return 1
    finally:
        line.clear()  # no-op after finish(); erases the live line before any traceback
    print(completion.strip(), file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return run(args.prefix, args.weights, args.prompt)
