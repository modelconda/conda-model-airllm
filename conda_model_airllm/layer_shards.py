"""AirLLM layer shards: a derived, shared, reference-counted cache artifact.

AirLLM streams a model one decoder layer at a time. Before its first run it SPLITS the checkpoint
into one file per layer (``splitted_model/``). That split is as large as the model, is deterministic
in the verified weights, and is expensive to produce, so it is treated like a cache blob:

* **Location.** ``<cache>/derived/airllm/<key>/`` (see ``paths.derived_dir``), never inside the
  environment's verified weights directory. ``key`` digests everything that determines the output:
  the AirLLM version, the (absent) compression mode, the on-disk shard format of this platform's
  persister, and every declared file's name and sha256. Environments with identical weights share
  one split.
* **Refcount.** ``<derived>/.ref`` is hardlinked into each environment's model directory as
  ``.airllm-ref-<key>``, so ``st_nlink`` counts the environments using the split -- the same
  refcount rule the weight blobs use. ``gc`` reaps a token once its pointer is gone and deletes a
  derived dir whose ``.ref`` is down to one link. When the hardlink cannot be made (the cache is on
  another filesystem), the dir is marked ``.retain`` and never collected automatically.
* **Completion.** The split runs under an exclusive ``flock`` on ``<derived>/.lock``. A ``.complete``
  marker is written only after the split returns cleanly. Without the marker, any partial
  ``splitted_model*`` directory is removed and the split is redone.

The on-disk names (``paths.LOCK_NAME`` and friends) belong to the runtime, because
``conda remove`` runs GC from base, where this adapter is never installed. This module produces the
split; ``conda_model_runtime.gc`` collects it. It never imports AirLLM: the split itself is the
caller's ``AutoModel.from_pretrained``, run inside ``prepared``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import stat
from contextlib import contextmanager
from typing import TYPE_CHECKING

from conda_model_runtime import paths
from conda_model_runtime.exceptions import InsufficientDiskSpaceError
from conda_model_runtime.paths import LOCK_NAME, MARKER_NAME, REF_NAME, RETAIN_NAME

from .exceptions import LayerShardError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

SPLIT_PREFIX = "splitted_model"
# Free space required before a split, as a multiple of the declared weight bytes.
SPLIT_HEADROOM = 1.1
_MARKER_SCHEMA = 1
_LOCK_ATTEMPTS = 10


def persister_format(platform: str) -> str:
    """AirLLM's on-disk shard format for ``platform`` (it picks the persister by ``sys.platform``)."""
    return "mlx" if platform == "darwin" else "safetensors"


def derived_key(pointer: dict, airllm_version: str, persister: str) -> str:
    """Stable digest of every input that determines the split output."""
    payload = {
        "airllm_version": airllm_version,
        "compression": None,
        "persister": persister,
        "files": sorted(
            [file["filename"], file["source_sha256"]] for file in pointer["files"]
        ),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def ref_token_name(key: str) -> str:
    return f"{paths.AIRLLM_REF_TOKEN_PREFIX}{key}"


def installed_airllm_version() -> str:
    """The installed AirLLM's version, read from its metadata without importing AirLLM."""
    try:
        version = importlib.metadata.version("airllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise LayerShardError(
            "AirLLM is not installed in this environment; the airllm-engine package provides "
            "it (reinstall the model, e.g. `conda install <model>[build=safetensors_*]`)"
        ) from exc
    if not version:
        raise LayerShardError(
            "the installed AirLLM has no version in its metadata; reinstall airllm-engine"
        )
    return version


def _require_directory(path: str) -> None:
    """Create ``path`` if needed and refuse a symlink or non-directory in its place."""
    try:
        os.makedirs(path, exist_ok=True)
        entry = os.lstat(path)
    except OSError as exc:
        raise LayerShardError(
            f"could not create the layer-shard directory {path}: {exc}"
        ) from exc
    if not stat.S_ISDIR(entry.st_mode):
        raise LayerShardError(f"layer-shard path is not a regular directory: {path}")


@contextmanager
def locked(derived: str, on_wait: Callable[[], None] | None = None) -> Iterator[None]:
    """Hold an exclusive ``flock`` on ``<derived>/.lock`` for the duration of the block.

    ``gc`` may delete the directory while this process waits. After acquiring the lock, the lock
    path must still name the locked inode; otherwise the directory is recreated and locked again.
    The lock is tried non-blocking first; if another process holds it, ``on_wait()`` is called once
    before blocking, so a caller can say it is waiting.
    """
    try:
        import fcntl
    except ImportError as exc:
        raise LayerShardError(
            "AirLLM layer shards need a POSIX host (linux-64 or osx-arm64)"
        ) from exc
    lock_path = os.path.join(derived, LOCK_NAME)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = -1
    waited = False
    for _ in range(_LOCK_ATTEMPTS):
        _require_directory(derived)
        try:
            fd = os.open(lock_path, flags, 0o644)
        except FileNotFoundError:
            continue  # the directory was collected between makedirs and open
        except OSError as exc:
            raise LayerShardError(
                f"could not open the layer-shard lock {lock_path}: {exc}"
            ) from exc
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if on_wait is not None and not waited:
                    waited = True
                    on_wait()
                fcntl.flock(fd, fcntl.LOCK_EX)
            if os.path.samestat(os.fstat(fd), os.lstat(lock_path)):
                break
        except FileNotFoundError:
            pass  # collected while we waited; retry on a fresh directory
        except OSError as exc:
            os.close(fd)
            raise LayerShardError(
                f"could not lock the layer-shard directory {derived}: {exc}"
            ) from exc
        os.close(fd)
        fd = -1
    if fd < 0:
        raise LayerShardError(
            f"could not lock the layer-shard directory {derived}: it kept being removed"
        )
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def ensure_reference(
    derived: str, pointer_dir: str, key: str, notify: Callable[[str], None]
) -> bool:
    """Hardlink ``<derived>/.ref`` into the environment. Returns whether the link exists.

    On a cross-filesystem cache (EXDEV) or a filesystem without hardlinks, the derived directory
    is marked ``.retain`` instead -- kept, never collected automatically -- and one notice is shown.
    """
    ref = os.path.join(derived, REF_NAME)
    try:
        fd = os.open(
            ref,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o644,
        )
        os.close(fd)
    except FileExistsError:
        pass
    except OSError as exc:
        raise LayerShardError(
            f"could not create the layer-shard reference {ref}: {exc}"
        ) from exc
    try:
        ref_stat = os.lstat(ref)
    except OSError as exc:
        raise LayerShardError(
            f"could not read the layer-shard reference {ref}: {exc}"
        ) from exc
    if not stat.S_ISREG(ref_stat.st_mode):
        raise LayerShardError(
            f"layer-shard reference {ref} is not a regular file; delete {derived} and run again"
        )

    token = os.path.join(pointer_dir, ref_token_name(key))
    try:
        token_stat = os.lstat(token)
    except FileNotFoundError:
        token_stat = None
    except OSError as exc:
        raise LayerShardError(
            f"could not read the layer-shard reference {token}: {exc}"
        ) from exc
    if token_stat is not None:
        if os.path.samestat(token_stat, ref_stat):
            return True
        if not (stat.S_ISREG(token_stat.st_mode) or stat.S_ISLNK(token_stat.st_mode)):
            raise LayerShardError(
                f"layer-shard reference {token} is not a regular file"
            )
        try:
            os.remove(token)  # stale: its derived dir was collected and rebuilt
        except OSError as exc:
            raise LayerShardError(
                f"could not replace the stale layer-shard reference {token}: {exc}"
            ) from exc
    try:
        os.link(ref, token)
        return True
    except OSError:
        # EXDEV (cache on another filesystem) is the expected case; any other refusal to link
        # (EPERM, EMLINK, a read-only env) likewise means the split cannot be refcounted. The split
        # itself is still valid, so retain it rather than guess when it becomes unreferenced.
        pass
    retain = os.path.join(derived, RETAIN_NAME)
    try:
        fd = os.open(retain, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.close(fd)
    except FileExistsError:
        return False
    except OSError as exc:
        raise LayerShardError(f"could not mark {derived} as retained: {exc}") from exc
    notify(
        f"layer shards in {derived} cannot be hardlink-counted from this environment (the "
        "cache is on another filesystem), so they are kept until you delete that directory."
    )
    return False


def _marker_complete(derived: str, key: str) -> bool:
    """Whether a valid ``.complete`` marker exists. A corrupt marker is an error, not a miss."""
    marker = os.path.join(derived, MARKER_NAME)
    try:
        entry = os.lstat(marker)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise LayerShardError(f"could not read {marker}: {exc}") from exc
    corrupt = LayerShardError(
        f"layer-shard marker {marker} is corrupt; delete {derived} and run again"
    )
    if not stat.S_ISREG(entry.st_mode) or entry.st_size > 4096:
        raise corrupt
    try:
        with open(marker, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise corrupt from exc
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != _MARKER_SCHEMA
        or data.get("key") != key
    ):
        raise corrupt
    return True


def _has_dangling_links(derived: str) -> bool:
    """AirLLM symlinks one-per-shard layers when it cannot hardlink; a dangling one is unusable."""
    for name in os.listdir(derived):
        if not name.startswith(SPLIT_PREFIX):
            continue
        split = os.path.join(derived, name)
        if os.path.islink(split) or not os.path.isdir(split):
            return True
        for entry in os.scandir(split):
            if entry.is_symlink() and not os.path.exists(entry.path):
                return True
    return False


def _clear(derived: str) -> None:
    """Remove the marker and any partial ``splitted_model*`` output before a fresh split."""
    try:
        marker = os.path.join(derived, MARKER_NAME)
        if os.path.lexists(marker):
            os.remove(marker)
        for name in os.listdir(derived):
            if not name.startswith(SPLIT_PREFIX):
                continue
            path = os.path.join(derived, name)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
    except OSError as exc:
        raise LayerShardError(
            f"could not clear partial layer shards in {derived}: {exc}"
        ) from exc


def _check_space(derived: str, pointer: dict) -> None:
    needed = math.ceil(SPLIT_HEADROOM * sum(f["size_bytes"] for f in pointer["files"]))
    try:
        free = shutil.disk_usage(derived).free
    except OSError as exc:
        raise LayerShardError(
            f"could not check free space under {derived}: {exc}"
        ) from exc
    if free < needed:
        raise InsufficientDiskSpaceError(derived, needed, free)


def _write_marker(derived: str, key: str, airllm_version: str) -> None:
    marker = os.path.join(derived, MARKER_NAME)
    tmp = marker + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "schema_version": _MARKER_SCHEMA,
                    "key": key,
                    "airllm_version": airllm_version,
                },
                fh,
                sort_keys=True,
            )
            fh.write("\n")
        os.replace(tmp, marker)
    except OSError as exc:
        raise LayerShardError(
            f"could not record completed layer shards in {marker}: {exc}"
        ) from exc


@contextmanager
def prepared(
    prefix: str,
    pointer_dir: str,
    pointer: dict,
    airllm_version: str,
    persister: str,
    notify: Callable[[str], None],
    on_wait: Callable[[], None] | None = None,
) -> Iterator[tuple[str, bool]]:
    """Hold the split lock and yield ``(derived, needs_split)`` for this environment's weights.

    When ``needs_split`` is false, ``derived`` already holds a complete split. When it is true, any
    partial output has been cleared, the disk preflight has passed and the split notice has been
    shown; the caller must split into ``derived`` inside the block (AirLLM's ``from_pretrained``
    with ``layer_shards_saving_path=derived``). The ``.complete`` marker is written only when the
    block exits without an exception, so a failed or interrupted split is redone by the next run.

    Either way the environment's reference token is in place before the block runs, so the lock
    can be released before generating: ``gc.sweep_derived`` skips a dir another env still holds.
    ``on_wait()`` is called once if another process holds the lock. Raises
    ``InsufficientDiskSpaceError`` when the derived filesystem is short on space, and
    ``LayerShardError`` for any other failure to prepare the directory.
    """
    key = derived_key(pointer, airllm_version, persister)
    try:
        paths.prepare_cache_dir(prefix)
    except OSError as exc:
        raise LayerShardError(
            f"could not prepare the shared model cache: {exc}"
        ) from exc
    derived = paths.derived_dir(prefix, key)
    with locked(derived, on_wait):
        ensure_reference(derived, pointer_dir, key, notify)
        if _marker_complete(derived, key):
            try:
                usable = not _has_dangling_links(derived)
            except OSError as exc:
                raise LayerShardError(
                    f"could not inspect the layer shards in {derived}: {exc}"
                ) from exc
            if usable:
                yield derived, False
                return
        _clear(derived)
        _check_space(derived, pointer)
        notify(
            f"splitting {pointer['model_id']} into per-layer shards under {derived} "
            "(one-time; later runs reuse them)"
        )
        yield derived, True
        _write_marker(derived, key, airllm_version)
