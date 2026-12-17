import errno
import json
import os
import sys
from pathlib import Path

import pytest
from conda_model_core import gc, paths

from conda_model_airllm import layer_shards
from tests.helpers import file_entry
from tests.helpers import pointer as make_pointer

REVISION = "2" * 40
VERSION = "4.0.0"


def _install(prefix: Path, pointer: dict) -> Path:
    model_dir = prefix / "share" / "conda-model" / pointer["model_id"]
    model_dir.mkdir(parents=True)
    (model_dir / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    return model_dir


@pytest.fixture(autouse=True)
def _default_cache(monkeypatch):
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)


@pytest.fixture
def env(tmp_path):
    if os.name == "nt":
        pytest.skip("AirLLM layer shards use POSIX flock (linux-64/osx-arm64 only)")
    prefix = tmp_path / "prefix"
    pointer = make_pointer(
        [
            file_entry("model.safetensors", b"weights", revision=REVISION),
            file_entry("config.json", b"{}", revision=REVISION),
        ],
        model_id="airllm-model",
        format="safetensors",
        quant="bf16",
        engine="airllm-engine",
        source_revision=REVISION,
        weights_subpath="",
    )
    return prefix, _install(prefix, pointer), pointer


def _ensure(prefix, model_dir, pointer):
    with layer_shards.prepared(
        str(prefix),
        str(model_dir),
        pointer,
        VERSION,
        layer_shards.persister_format(sys.platform),
        [].append,
    ) as (derived, needs_split):
        if needs_split:
            (Path(derived) / "splitted_model").mkdir()
    return derived


def test_env_only_gc_reaps_token_and_sweep_collects_derived(env):
    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))

    assert gc.sweep(str(prefix)) == []
    assert derived.is_dir()

    (model_dir / "conda-model.json").unlink()
    assert gc._main(["--env-only", str(prefix)]) == 0
    assert not model_dir.exists()
    assert (derived / paths.REF_NAME).stat().st_nlink == 1
    assert derived.is_dir()

    assert gc.sweep(str(prefix)) == [str(derived)]
    assert not derived.exists()


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_sweep_keeps_derived_dir_referenced_by_another_env(tmp_path):
    root = tmp_path / "root"
    first, second = root / "envs" / "a", root / "envs" / "b"
    pointer = make_pointer(
        [
            file_entry("model.safetensors", b"weights", revision=REVISION),
            file_entry("config.json", b"{}", revision=REVISION),
        ],
        model_id="airllm-model",
        format="safetensors",
        quant="bf16",
        engine="airllm-engine",
        source_revision=REVISION,
        weights_subpath="",
    )
    dirs = [_install(prefix, pointer) for prefix in (first, second)]
    derived = Path(_ensure(first, dirs[0], pointer))
    assert _ensure(second, dirs[1], pointer) == str(derived)

    (dirs[0] / "conda-model.json").unlink()
    assert gc.sweep(str(first)) == []
    assert derived.is_dir()
    assert (derived / paths.REF_NAME).stat().st_nlink == 2


def test_sweep_never_collects_retained_derived_dir(env, monkeypatch):
    prefix, model_dir, pointer = env
    with monkeypatch.context() as patch:
        patch.setattr(
            layer_shards.os,
            "link",
            lambda src, dst: (_ for _ in ()).throw(OSError(errno.EXDEV, "x")),
        )
        derived = Path(_ensure(prefix, model_dir, pointer))
    (model_dir / "conda-model.json").unlink()

    assert gc.sweep(str(prefix)) == []
    assert derived.is_dir()


def test_sweep_skips_derived_dir_under_explicit_cache_override(env, monkeypatch):
    prefix, model_dir, pointer = env
    monkeypatch.setenv("CONDA_MODEL_CACHE", str(prefix.parent / "override"))
    derived = Path(_ensure(prefix, model_dir, pointer))
    (model_dir / "conda-model.json").unlink()

    assert gc.sweep(str(prefix)) == []
    assert derived.is_dir()


def test_sweep_skips_a_locked_derived_dir(env):
    import fcntl

    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))
    (model_dir / "conda-model.json").unlink()
    gc.reap_orphaned_env_weights(str(prefix))

    fd = os.open(derived / paths.LOCK_NAME, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert gc.sweep_derived(paths.cache_dir(str(prefix))) == []
    finally:
        os.close(fd)
    assert gc.sweep_derived(paths.cache_dir(str(prefix))) == [str(derived)]


def test_sweep_ignores_unowned_cache(tmp_path):
    cache = tmp_path / "cache"
    stray = Path(paths.derived_root(str(cache))) / ("a" * 64)
    stray.mkdir(parents=True)

    assert gc.sweep_derived(str(cache)) == []
    assert stray.is_dir()
