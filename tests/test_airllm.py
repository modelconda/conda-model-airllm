"""AirLLM engine: runtime hand-off, the conda-model-airllm adapter, layer-shard cache, and GC."""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from conda_model_airllm import cli as adapter
from conda_model_airllm import driver, layer_shards
from conda_model_airllm.exceptions import LayerShardError
from conda_model_plugin import subcommand
from conda_model_runtime import cli, dispatch, ensure, gc, paths
from conda_model_runtime.exceptions import (
    InsufficientDiskSpaceError,
    ModelMaterializationError,
    PointerValidationError,
)

from tests.helpers import ANSI_STYLE, file_entry
from tests.helpers import pointer as make_pointer

ROOT = Path(__file__).resolve().parents[2]
REVISION = "2" * 40
VERSION = "4.0.0"


def _install(prefix: Path, pointer: dict) -> Path:
    model_dir = prefix / "share" / "conda-model" / pointer["model_id"]
    model_dir.mkdir(parents=True)
    (model_dir / "conda-model.json").write_text(json.dumps(pointer), encoding="utf-8")
    return model_dir


@pytest.fixture(autouse=True)
def _default_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONDA_MODEL_CACHE", raising=False)


@pytest.fixture
def env(tmp_path: Path) -> tuple[Path, Path, dict]:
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


def _key(pointer: dict, platform: str = sys.platform) -> str:
    return layer_shards.derived_key(
        pointer, VERSION, layer_shards.persister_format(platform)
    )


def _derived(prefix: Path, pointer: dict, platform: str = sys.platform) -> Path:
    return Path(paths.derived_dir(str(prefix), _key(pointer, platform)))


# --- dispatch tables ---------------------------------------------------------------------------


def test_airllm_is_run_only():
    pointer = {"task": "text-generation", "engine": "airllm-engine"}

    assert dispatch._run_handler_for(pointer) is dispatch._run_airllm
    assert dispatch._serve_handler_for(pointer) is None
    assert "airllm-engine" not in dispatch._ENGINE_CHAT


def test_chat_on_airllm_suggests_run_but_no_endpoint(monkeypatch, capsys):
    pointer = {"task": "text-generation", "engine": "airllm-engine"}
    monkeypatch.setattr(cli, "_load_pointer", lambda prefix, model: ("p", pointer))
    monkeypatch.setattr(subcommand, "_load_pointers", lambda prefix: {"m": pointer})

    assert cli._cmd_chat("/prefix", "m", []) == 2
    assert subcommand._cmd_chat("/prefix", "m") == 2
    err = capsys.readouterr().err
    assert "cm run" in err and "conda model run" in err
    assert "serve" not in err


# --- runtime hand-off ----------------------------------------------------------------------------


@pytest.fixture
def adapter_prefix(tmp_path: Path) -> Path:
    prefix = tmp_path / "prefix"
    script = prefix / "bin" / "python"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return prefix


class _Recorder:
    def __init__(self, status: int = 0) -> None:
        self.calls: list[tuple[list[str], dict]] = []
        self.status = status

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, self.status)


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
@pytest.mark.parametrize("msg_prefix", ["cm", "conda model"])
def test_run_hands_off_to_target_python_module(adapter_prefix, monkeypatch, msg_prefix):
    recorder = _Recorder(status=7)
    monkeypatch.setattr(dispatch.subprocess, "run", recorder)
    monkeypatch.setattr(dispatch, "MSG_PREFIX", msg_prefix)

    status = dispatch._run_airllm(str(adapter_prefix), "/weights", "hello")

    assert status == 7  # the adapter's exit status is forwarded
    [(argv, kwargs)] = recorder.calls
    assert argv == [
        str(adapter_prefix / "bin" / "python"),
        "-I",
        "-m",
        "conda_model_airllm",
        "run",
        str(adapter_prefix),
        "/weights",
        "hello",
    ]
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["env"][dispatch.MSG_PREFIX_ENV] == msg_prefix


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_extra_args_are_reported_as_ignored(adapter_prefix, monkeypatch, capsys):
    recorder = _Recorder()
    monkeypatch.setattr(dispatch.subprocess, "run", recorder)

    assert dispatch._run_airllm(str(adapter_prefix), "/w", "hi", ["--temp", "0"]) == 0

    assert "ignored for AirLLM" in capsys.readouterr().err
    assert "--temp" not in recorder.calls[0][0]


def test_missing_target_python_is_reported(tmp_path, monkeypatch, capsys):
    recorder = _Recorder()
    monkeypatch.setattr(dispatch.subprocess, "run", recorder)

    assert dispatch._run_airllm(str(tmp_path), "/w", "hi") == 1

    err = capsys.readouterr().err
    assert f"Python not found in {tmp_path}" in err
    assert recorder.calls == []


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_exec_failure_is_reported(adapter_prefix, monkeypatch, capsys):
    def refuse(argv, **kwargs):
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(dispatch.subprocess, "run", refuse)

    assert dispatch._run_airllm(str(adapter_prefix), "/w", "hi") == 1
    assert "failed to exec AirLLM module" in capsys.readouterr().err


def test_runtime_dispatch_never_imports_the_adapter():
    code = """
import sys
from conda_model_runtime import cli, dispatch, gc

handler = dispatch._run_handler_for(
    {"task": "text-generation", "engine": "airllm-engine"}
)
assert handler is dispatch._run_airllm
assert "conda_model_airllm" not in sys.modules
assert "airllm" not in sys.modules and "torch" not in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "runtime")

    subprocess.run([sys.executable, "-S", "-c", code], check=True, env=env)


# --- the adapter, run as a process against stub AirLLM/torch modules ------------------------------

# Stubs mirror the AirLLM internals the driver hooks: module-global `tqdm` in `airllm.utils` (split)
# and `airllm.airllm_llama_mlx` (per-token 'running layers'), `load_layer_to_cpu` + `layer_names` on
# the torch model, and HF `generate(streamer=)`. The stub `tqdm` is noisy, like the real one. Like
# AirLLM, `from_pretrained` splits only when the shards are missing.
_STUBS = {
    "airllm-4.0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: airllm\nVersion: 4.0.0\n",
    "torch/__init__.py": """
import os
import sys

if os.environ.get("AIRLLM_STUB_TORCH_MARKER"):
    sys.stderr.write("<torch imported>")
    sys.stderr.flush()


class cuda:
    @staticmethod
    def is_available():
        return False
""",
    "mlx/__init__.py": "",
    "mlx/core.py": "def array(value):\n    return value\n",
    "transformers/__init__.py": """
class GenerationConfig:
    eos_token_id = [9]

    @classmethod
    def from_pretrained(cls, path):
        return cls()
""",
    "airllm/_bar.py": """
import sys


def tqdm(iterable, desc="", **kwargs):
    print(f"{desc or 'split'} bar", file=sys.stderr)
    return iterable
""",
    "airllm/utils.py": """
from airllm._bar import tqdm


def split(count):
    for _ in tqdm(range(count)):
        pass
""",
    "airllm/airllm_llama_mlx.py": """
from airllm._bar import tqdm


def run_layers(count):
    for _ in tqdm(range(count), desc="running layers"):
        pass
""",
    "airllm/__init__.py": """
import json
import os

from airllm import airllm_llama_mlx, utils

LAYERS = 4


class _Ids(list):
    shape = (1, 2)

    def to(self, device):
        return self

    def numpy(self):
        return [list(self[0])]


class _Tokenizer:
    chat_template = "{{ messages }}"
    eos_token_id = 9

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "<chat>" + messages[0]["content"]

    def __call__(self, text, return_tensors, add_special_tokens=True):
        return {"input_ids": _Ids([[1, 2]])}

    def decode(self, tokens, skip_special_tokens):
        return " completion:" + ",".join(str(t) for t in tokens) + " "


class _Step:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Result:
    sequences = [[1, 2, 3, 4]]


class _Model:
    tokenizer = _Tokenizer()
    layer_names = [f"model.layers.{i}" for i in range(LAYERS)]

    def __init__(self):
        if os.environ.get("AIRLLM_STUB_NO_LAYER_HOOK"):
            self.load_layer_to_cpu = None

    def load_layer_to_cpu(self, name):
        return {}

    def generate(self, ids, streamer=None, **kwargs):
        if streamer is not None:
            streamer.put(ids)
        for token in (3, 4):
            if callable(self.load_layer_to_cpu):
                for name in self.layer_names:
                    self.load_layer_to_cpu(name)
            if streamer is not None:
                streamer.put([token])
        if streamer is not None:
            streamer.end()
        return _Result()

    def model_generate(self, x, temperature=0):
        for value in (3, 4, 9, 99):
            airllm_llama_mlx.run_layers(LAYERS)
            yield _Step(value)


class AutoModel:
    @staticmethod
    def from_pretrained(path, **kwargs):
        with open(os.environ["AIRLLM_STUB_LOG"], "a") as fh:
            fh.write(json.dumps({"path": path, "kwargs": kwargs}) + "\\n")
        print("airllm progress noise")
        shards = os.path.join(kwargs["layer_shards_saving_path"], "splitted_model")
        if not os.path.isdir(shards):
            os.makedirs(shards)
            utils.split(3)
            if os.environ.get("AIRLLM_STUB_SPLIT_FAIL"):
                raise RuntimeError("stub split failed")
            with open(os.path.join(shards, "model.layers.0.safetensors"), "w") as fh:
                fh.write("layer")
        return _Model()
""",
}


@pytest.fixture
def stub_env(env, tmp_path):
    """``(prefix, model_dir, pointer, run)``: ``run(platform, **env)`` runs the adapter."""
    prefix, model_dir, pointer = env
    stubs = tmp_path / "stubs"
    for relative, source in _STUBS.items():
        target = stubs / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    log = tmp_path / "from_pretrained.jsonl"

    def command(platform, **extra_env):
        environ = dict(os.environ, PYTHONPATH=str(stubs), AIRLLM_STUB_LOG=str(log))
        for name in (dispatch.VERBOSE_ENV, dispatch.MSG_PREFIX_ENV, "NO_COLOR"):
            environ.pop(name, None)
        environ.update(extra_env)
        code = (
            # urllib.request's module-level ``sys.platform == 'darwin'`` branch imports the
            # macOS-only _scproxy, so import it (with the real platform) before faking darwin.
            "import urllib.request; "
            f"import sys; sys.platform = {platform!r}; import runpy; "
            "runpy.run_module('conda_model_airllm', run_name='__main__', alter_sys=True)"
        )
        argv = [sys.executable, "-c", code, "run", str(prefix), str(model_dir), "hi"]
        return argv, environ

    def calls():
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]

    return SimpleNamespace(
        prefix=prefix,
        model_dir=model_dir,
        pointer=pointer,
        command=command,
        calls=calls,
    )


def _adapter(stub_env, platform, check=True, **extra_env):
    argv, environ = stub_env.command(platform, **extra_env)
    proc = subprocess.run(argv, capture_output=True, text=True, env=environ)
    if check:
        assert proc.returncode == 0, proc.stderr
    return proc


def _split_notice(prefix_text: str, derived: Path) -> str:
    return (
        f"{prefix_text}: splitting airllm-model into per-layer shards under {derived} "
        "(one-time; later runs reuse them)\n"
    )


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_adapter_splits_then_generates_in_one_quiet_process(stub_env, platform):
    derived = _derived(stub_env.prefix, stub_env.pointer, platform)

    proc = _adapter(stub_env, platform)

    assert stub_env.calls() == [
        {
            "path": str(stub_env.model_dir),
            "kwargs": {"layer_shards_saving_path": str(derived), "device": "cpu"},
        }
    ]
    # Only the new tokens are decoded; MLX generation stops at EOS.
    assert proc.stdout == "completion:3,4\n"
    # AirLLM's own prints and bars are gone; off a terminal only notices and summaries remain.
    assert "noise" not in proc.stderr and "bar" not in proc.stderr
    assert "\r" not in proc.stderr and "\x1b" not in proc.stderr
    notice = re.escape(_split_notice("conda model", derived))
    assert re.fullmatch(
        notice + r"✓ airllm-model  split 3 layers in \d+s · one-time\n"
        r"✓ airllm-model  2 tokens in \d+s · \d+\.\d s/tok\n",
        proc.stderr,
    ), proc.stderr
    assert (derived / paths.MARKER_NAME).is_file()
    token = stub_env.model_dir / f".airllm-ref-{_key(stub_env.pointer, platform)}"
    assert os.path.samestat(token.stat(), (derived / paths.REF_NAME).stat())


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_second_run_reuses_the_split(stub_env):
    derived = _derived(stub_env.prefix, stub_env.pointer, "linux")
    _adapter(stub_env, "linux")
    marker = derived / paths.MARKER_NAME
    before = marker.stat().st_mtime_ns

    proc = _adapter(stub_env, "linux")

    assert proc.stdout == "completion:3,4\n"
    assert re.fullmatch(
        r"✓ airllm-model  2 tokens in \d+s · \d+\.\d s/tok\n", proc.stderr
    ), proc.stderr
    assert marker.stat().st_mtime_ns == before
    assert len(stub_env.calls()) == 2


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_notices_use_the_runtime_message_prefix(stub_env):
    derived = _derived(stub_env.prefix, stub_env.pointer, "linux")

    proc = _adapter(stub_env, "linux", **{dispatch.MSG_PREFIX_ENV: "cm"})

    assert proc.stderr.startswith(_split_notice("cm", derived))


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_failed_split_leaves_no_marker_and_is_redone(stub_env):
    derived = _derived(stub_env.prefix, stub_env.pointer, "linux")

    failed = _adapter(stub_env, "linux", check=False, AIRLLM_STUB_SPLIT_FAIL="1")

    assert failed.returncode != 0
    assert failed.stdout == ""
    assert (
        "RuntimeError: stub split failed" in failed.stderr
    )  # third-party traceback kept
    assert not (derived / paths.MARKER_NAME).exists()
    assert (derived / "splitted_model").is_dir()  # the partial output is still there

    proc = _adapter(stub_env, "linux")

    assert proc.stderr.startswith(_split_notice("conda model", derived))
    assert "split 3 layers" in proc.stderr
    assert (derived / paths.MARKER_NAME).is_file()
    assert (derived / "splitted_model" / "model.layers.0.safetensors").is_file()


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_adapter_verbose_keeps_raw_output(stub_env, platform):
    proc = _adapter(stub_env, platform, **{dispatch.VERBOSE_ENV: "1"})

    assert proc.stdout == "completion:3,4\n"
    assert "airllm progress noise" in proc.stderr
    assert "split bar" in proc.stderr
    if platform == "darwin":
        assert "running layers bar" in proc.stderr
    assert "splitting airllm-model into per-layer shards" in proc.stderr
    assert "✓" not in proc.stderr and "\r" not in proc.stderr


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_usage_error_exits_2(stub_env):
    argv, environ = stub_env.command("linux")
    proc = subprocess.run(argv[:4], capture_output=True, text=True, env=environ)

    assert proc.returncode == 2
    assert "usage: conda-model-airllm" in proc.stderr


def test_adapter_help_does_not_import_torch_or_airllm():
    code = """
import sys
from conda_model_airllm import cli

try:
    cli.main(["--help"])
except SystemExit as exc:
    assert exc.code == 0
assert "torch" not in sys.modules and "airllm" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "conda-model-airllm" in proc.stdout and "run" in proc.stdout


def _plain(text: str) -> str:
    """Drop colour codes, keeping the in-place redraw sequence (``\\r\\x1b[2K``)."""
    return ANSI_STYLE.sub("", text)


def _adapter_on_tty(stub_env, platform, **extra_env):
    """Run the adapter with stderr on a pseudo-terminal; returns (stdout, raw stderr text)."""
    import pty

    extra_env.setdefault("TERM", "xterm-256color")
    argv, environ = stub_env.command(platform, **extra_env)
    master, slave = pty.openpty()
    child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=slave, env=environ)
    os.close(slave)
    chunks = []
    # Drain while the child runs: macOS drops unread pty data once the slave closes.
    while True:
        try:
            chunk = os.read(master, 65536)
        except OSError:  # EIO: the child closed its side
            break
        if not chunk:
            break
        chunks.append(chunk)
    os.close(master)
    stdout = child.stdout.read().decode("utf-8")
    child.stdout.close()
    assert child.wait() == 0
    return stdout, b"".join(chunks).decode("utf-8").replace("\r\n", "\n")


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_adapter_draws_one_live_line_on_a_terminal(stub_env, platform):
    _adapter(stub_env, platform)  # split first, so this run only loads and generates
    stdout, raw = _adapter_on_tty(stub_env, platform)
    stderr = _plain(raw)

    assert stdout == "completion:3,4\n"
    assert ANSI_STYLE.search(raw)  # coloured on a terminal
    assert "\r\x1b[2K" in stderr
    assert re.search(r"airllm-model  starting AirLLM… +\d+s", stderr), stderr
    assert re.search(r"airllm-model  loading model… +\d+s", stderr), stderr
    assert re.search(
        r"airllm-model  token 1 +[▰▱]{10}  layer \d/4 · — s/tok · \d+s", stderr
    ), stderr
    assert re.search(
        r"airllm-model  token 2 +[▰▱]{10}  layer \d/4 · \d+\.\d s/tok · \d+s", stderr
    ), stderr
    # The live line is cleared, then replaced by the summary on its own line.
    final = stderr.rsplit("\r\x1b[2K", 1)[1]
    assert re.fullmatch(r"✓ airllm-model  2 tokens in \d+s · \d+\.\d s/tok\n", final), (
        final
    )
    assert "noise" not in stderr and " bar" not in stderr
    assert "splitting" not in stderr


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_draws_before_importing_torch(stub_env):
    _, raw = _adapter_on_tty(stub_env, "linux", AIRLLM_STUB_TORCH_MARKER="1")
    stderr = _plain(raw)

    assert "<torch imported>" in stderr
    assert stderr.index("starting AirLLM…") < stderr.index("<torch imported>")


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_draws_the_split_then_loads_and_generates(stub_env):
    stdout, raw = _adapter_on_tty(stub_env, "linux")
    stderr = _plain(raw)

    assert stdout == "completion:3,4\n"
    starting = stderr.index("starting AirLLM…")
    notice = stderr.index("conda model: splitting airllm-model into per-layer shards")
    bar = re.search(
        r"airllm-model  splitting layers +▰{10}  3/3 · one-time · \d+s", stderr
    )
    assert bar, stderr
    split = re.search(r"✓ airllm-model  split 3 layers in \d+s · one-time\n", stderr)
    assert split, stderr
    loading = stderr.index("loading model…", split.end())
    token = stderr.index("token 1", loading)
    assert starting < notice < bar.start() < split.start() < loading < token
    final = stderr.rsplit("\r\x1b[2K", 1)[1]
    assert re.fullmatch(r"✓ airllm-model  2 tokens in \d+s · \d+\.\d s/tok\n", final)


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_omits_the_layer_field_without_its_hook(stub_env):
    _adapter(stub_env, "linux")
    stdout, raw = _adapter_on_tty(stub_env, "linux", AIRLLM_STUB_NO_LAYER_HOOK="1")
    stderr = _plain(raw)

    assert stdout == "completion:3,4\n"
    assert re.search(r"airllm-model  token 2 +\d+\.\d s/tok · \d+s", stderr), stderr
    assert "layer" not in stderr
    assert "▰" not in stderr and "▱" not in stderr
    assert "✓ airllm-model  2 tokens in " in stderr


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_honours_no_color_on_a_terminal(stub_env):
    _, raw = _adapter_on_tty(stub_env, "linux", NO_COLOR="1")

    assert not ANSI_STYLE.search(raw)
    assert "\r\x1b[2K" in raw  # still redrawn in place
    assert "✓ airllm-model  2 tokens in " in raw


# --- the adapter's single-process flow, in-process with a fake engine ----------------------------


class _FakeEngine:
    """Stands in for ``driver.load``/``driver.generate``; ``load`` splits when asked to."""

    def __init__(self, monkeypatch, fail_split: bool = False) -> None:
        self.loads: list[tuple[str, bool]] = []
        self.lock_free_at_generate: list[bool] = []
        self.fail_split = fail_split
        monkeypatch.setattr(driver, "load", self.load)
        monkeypatch.setattr(driver, "generate", self.generate)
        monkeypatch.setattr(layer_shards, "installed_airllm_version", lambda: VERSION)

    def load(self, weights, shards, progress, verbose, split):
        self.loads.append((shards, split))
        if split:
            (Path(shards) / "splitted_model").mkdir()
            if self.fail_split:
                raise RuntimeError("engine failed mid-split")
        return SimpleNamespace(shards=shards), "cpu"

    def generate(self, model, device, weights, prompt, progress, verbose):
        import fcntl

        fd = os.open(os.path.join(model.shards, paths.LOCK_NAME), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.lock_free_at_generate.append(True)
        except BlockingIOError:
            self.lock_free_at_generate.append(False)
        finally:
            os.close(fd)
        return f" answer to {prompt} "


def test_adapter_run_splits_under_the_lock_and_generates_without_it(
    env, monkeypatch, capsys
):
    prefix, model_dir, pointer = env
    engine = _FakeEngine(monkeypatch)
    derived = str(_derived(prefix, pointer))

    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 0
    assert adapter.main(["run", str(prefix), str(model_dir), "again"]) == 0

    assert engine.loads == [(derived, True), (derived, False)]
    assert engine.lock_free_at_generate == [True, True]
    out = capsys.readouterr().out
    assert out == "answer to hi\nanswer to again\n"


def test_adapter_run_failed_split_propagates_and_is_redone(env, monkeypatch):
    prefix, model_dir, pointer = env
    engine = _FakeEngine(monkeypatch, fail_split=True)
    derived = _derived(prefix, pointer)

    with pytest.raises(RuntimeError, match="engine failed mid-split"):
        adapter.main(["run", str(prefix), str(model_dir), "hi"])
    assert not (derived / paths.MARKER_NAME).exists()

    engine.fail_split = False
    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 0
    assert engine.loads == [(str(derived), True), (str(derived), True)]
    assert (derived / paths.MARKER_NAME).is_file()


def test_adapter_run_reports_the_disk_preflight_before_loading(
    env, monkeypatch, capsys
):
    prefix, model_dir, _ = env
    engine = _FakeEngine(monkeypatch)
    monkeypatch.setattr(
        layer_shards.shutil, "disk_usage", lambda path: SimpleNamespace(free=0)
    )
    monkeypatch.setenv(dispatch.MSG_PREFIX_ENV, "cm")

    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 1

    assert engine.loads == []
    assert "cm: not enough free disk space" in capsys.readouterr().err


def test_adapter_run_reports_missing_airllm(env, monkeypatch, capsys):
    prefix, model_dir, _ = (
        env  # the real metadata probe: AirLLM is absent from the test env
    )
    loads = []
    monkeypatch.setattr(driver, "load", lambda *args, **kwargs: loads.append(args))

    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 1

    assert "AirLLM is not installed in this environment" in capsys.readouterr().err
    assert loads == []


def test_adapter_run_reports_an_unreadable_pointer(tmp_path, capsys):
    assert adapter.main(["run", str(tmp_path), str(tmp_path / "missing"), "hi"]) == 1

    err = capsys.readouterr().err
    assert err.startswith("conda model: could not read the model pointer ")


class _FakeTerminal:
    """A stderr stand-in that claims to be a terminal and records every write."""

    def __init__(self) -> None:
        self.text = ""

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.text += text
        return len(text)

    def flush(self) -> None:
        pass


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_adapter_notice_is_its_own_line_above_the_live_line(env, monkeypatch):
    prefix, model_dir, _ = env
    _FakeEngine(monkeypatch)
    terminal = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.delenv(dispatch.VERBOSE_ENV, raising=False)

    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 0

    assert "airllm-model  starting AirLLM…" in _plain(terminal.text)
    assert re.search(
        r"(?:^|\r\x1b\[2K)[a-z ]+: splitting airllm-model into [^\r]*\n", terminal.text
    ), terminal.text
    # The live line is erased and replaced by the summary.
    assert re.search(
        r"\r\x1b\[2K[^\r]*airllm-model\S*  0 tokens in 0s\n$", terminal.text
    )


def test_adapter_status_line_is_off_when_verbose(env, monkeypatch):
    prefix, model_dir, _ = env
    _FakeEngine(monkeypatch)
    terminal = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "1")

    assert adapter.main(["run", str(prefix), str(model_dir), "hi"]) == 0

    assert "\r" not in terminal.text
    assert "splitting airllm-model" in terminal.text


def test_airllm_version_probe_requires_airllm_in_the_env():
    with pytest.raises(LayerShardError, match="airllm-engine package provides it"):
        layer_shards.installed_airllm_version()


def test_driver_never_deletes_the_verified_weights():
    source = Path(driver.__file__).read_text(encoding="utf-8")

    assert "delete_original=" not in source
    assert "layer_shards_saving_path=shards" in source
    assert 'device = "cuda:0" if torch.cuda.is_available() else "cpu"' in source


def test_layer_shard_error_is_a_materialization_error():
    assert issubclass(LayerShardError, ModelMaterializationError)


# --- lock --------------------------------------------------------------------------------------


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_lock_wait_is_reported_once(env):
    import fcntl

    prefix, _, pointer = env
    derived = _derived(prefix, pointer)
    derived.mkdir(parents=True)
    holder = os.open(derived / paths.LOCK_NAME, os.O_RDWR | os.O_CREAT)
    fcntl.flock(holder, fcntl.LOCK_EX)
    waits: list[float] = []
    entered = threading.Event()

    def contender():
        with layer_shards.locked(str(derived), lambda: waits.append(time.time())):
            entered.set()

    thread = threading.Thread(target=contender)
    thread.start()
    deadline = time.time() + 5
    while not waits and time.time() < deadline:
        time.sleep(0.01)
    assert len(waits) == 1 and not entered.is_set()
    os.close(holder)
    thread.join(5)
    assert entered.is_set() and len(waits) == 1


@pytest.mark.posix(
    reason="AirLLM layer shards use POSIX flock (airllm-engine targets linux-64/osx-arm64)"
)
def test_uncontended_lock_does_not_report_a_wait(env):
    prefix, _, pointer = env
    derived = _derived(prefix, pointer)
    waits = []

    with layer_shards.locked(str(derived), lambda: waits.append(1)):
        pass

    assert waits == []


# --- --verbose front ends ---------------------------------------------------------------------------


def test_cm_run_verbose_sets_the_env_and_leaves_the_prompt(monkeypatch):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    seen = {}
    monkeypatch.setattr(cli, "_self_prefix", lambda: "/prefix")
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra: (
            seen.update(model=model, prompt=prompt, extra=extra) or 0
        ),
    )

    assert cli.main(["run", "tiny", "Name", "--verbose", "colors", "--", "-x"]) == 0

    assert seen == {"model": "tiny", "prompt": "Name colors", "extra": ["-x"]}
    assert os.environ[dispatch.VERBOSE_ENV] == "1"


def test_cm_run_without_verbose_leaves_the_env(monkeypatch):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    monkeypatch.setattr(cli, "_self_prefix", lambda: "/prefix")
    monkeypatch.setattr(cli, "_cmd_run", lambda *args: 0)

    assert cli.main(["run", "tiny", "hi"]) == 0
    assert os.environ[dispatch.VERBOSE_ENV] == "0"


@pytest.mark.parametrize("verbose", [True, False])
def test_conda_model_run_verbose_flag(monkeypatch, verbose):
    import argparse

    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    parser = argparse.ArgumentParser()
    subcommand.configure_parser(parser)
    argv = ["run", "tiny", "Name", "colors"] + (["--verbose"] if verbose else [])
    args = parser.parse_args(argv)
    seen = {}
    monkeypatch.setattr(subcommand, "_target_prefix", lambda args: "/prefix")
    monkeypatch.setattr(subcommand.sys, "argv", ["conda", "model", *argv])
    monkeypatch.setattr(
        subcommand,
        "_cmd_run",
        lambda prefix, model, **kw: seen.update(kw, model=model) or 0,
    )

    assert subcommand.execute(args) == 0

    assert seen["text"] == "Name colors"
    assert os.environ[dispatch.VERBOSE_ENV] == ("1" if verbose else "0")


# --- layer-shard cache ----------------------------------------------------------------------------


def test_derived_key_is_stable_and_content_addressed():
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
    reordered = dict(pointer, files=list(reversed(pointer["files"])))
    renamed = dict(pointer, model_id="other-name", source_revision="3" * 40)

    key = layer_shards.derived_key(pointer, VERSION, "safetensors")
    assert key == layer_shards.derived_key(reordered, VERSION, "safetensors")
    assert key == layer_shards.derived_key(renamed, VERSION, "safetensors")
    assert key != layer_shards.derived_key(pointer, "4.0.1", "safetensors")
    assert key != layer_shards.derived_key(pointer, VERSION, "mlx")
    changed = dict(
        pointer,
        files=[
            file_entry("model.safetensors", b"other", revision=REVISION),
            pointer["files"][1],
        ],
    )
    assert key != layer_shards.derived_key(changed, VERSION, "safetensors")


def test_derived_dir_lives_in_the_shared_cache(tmp_path):
    prefix = tmp_path / "root" / "envs" / "work"

    assert paths.derived_dir(str(prefix), "k") == str(
        tmp_path / "root" / "conda-model-cache" / "derived" / "airllm" / "k"
    )


def _ensure(prefix: Path, model_dir: Path, pointer: dict, split=None, notes=None):
    """Prepare the split the way the adapter does, running ``split(derived)`` when needed."""

    def default_split(derived: str) -> None:
        (Path(derived) / "splitted_model").mkdir()

    with layer_shards.prepared(
        str(prefix),
        str(model_dir),
        pointer,
        VERSION,
        layer_shards.persister_format(sys.platform),
        (notes if notes is not None else []).append,
    ) as (derived, needs_split):
        if needs_split:
            (split or default_split)(derived)
    return derived


def test_disk_preflight_raises_before_splitting(env, monkeypatch):
    prefix, model_dir, pointer = env
    total = sum(f["size_bytes"] for f in pointer["files"])
    monkeypatch.setattr(
        layer_shards.shutil, "disk_usage", lambda path: SimpleNamespace(free=total)
    )

    def split(derived):
        raise AssertionError("must not split without space")

    with pytest.raises(InsufficientDiskSpaceError) as caught:
        _ensure(prefix, model_dir, pointer, split=split)
    assert isinstance(caught.value, ModelMaterializationError)
    assert "not enough free disk space" in str(caught.value)
    assert caught.value.needed_bytes > total


def test_split_failure_inside_the_block_writes_no_marker(env):
    prefix, model_dir, pointer = env
    derived = _derived(prefix, pointer)

    def split(path):
        (Path(path) / "splitted_model").mkdir()
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _ensure(prefix, model_dir, pointer, split=split)
    assert not (derived / paths.MARKER_NAME).exists()

    splits = []
    _ensure(prefix, model_dir, pointer, split=lambda p: splits.append(p) or None)
    assert splits == [str(derived)]  # partial output cleared and redone


def test_corrupt_marker_is_a_layer_shard_error(env):
    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))
    (derived / paths.MARKER_NAME).write_text("{not json", encoding="utf-8")

    with pytest.raises(LayerShardError, match="is corrupt"):
        _ensure(prefix, model_dir, pointer)


def test_dangling_passthrough_link_forces_a_resplit(env):
    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))
    (derived / "splitted_model" / "model.layers.1.safetensors").symlink_to(
        derived / "gone.safetensors"
    )
    splits = []

    def split(path):
        splits.append(path)
        (Path(path) / "splitted_model").mkdir()

    assert _ensure(prefix, model_dir, pointer, split=split) == str(derived)
    assert splits == [str(derived)]


def test_concurrent_runs_split_exactly_once(env):
    prefix, model_dir, pointer = env
    splits = []
    lock = threading.Lock()

    def split(derived):
        with lock:
            splits.append(derived)
        time.sleep(0.2)
        (Path(derived) / "splitted_model").mkdir()

    results: list[str] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(_ensure(prefix, model_dir, pointer, split))
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(splits) == 1
    assert len(set(results)) == 1 and len(results) == 4


def test_reference_token_is_a_hardlink_to_the_derived_ref(env):
    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))
    token = model_dir / f".airllm-ref-{_key(pointer)}"

    assert os.path.samestat(token.stat(), (derived / paths.REF_NAME).stat())
    assert (derived / paths.REF_NAME).stat().st_nlink == 2
    assert not (derived / paths.RETAIN_NAME).exists()


def test_cross_filesystem_reference_retains_with_one_notice(env, monkeypatch):
    prefix, model_dir, pointer = env

    def exdev(src, dst):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(layer_shards.os, "link", exdev)
    notes: list[str] = []

    derived = Path(_ensure(prefix, model_dir, pointer, notes=notes))
    _ensure(prefix, model_dir, pointer, notes=notes)

    assert (derived / paths.RETAIN_NAME).is_file()
    assert [note for note in notes if "hardlink-counted" in note] == [notes[0]]
    assert not list(model_dir.glob(".airllm-ref-*"))


def test_pointer_cannot_declare_a_reference_token():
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
    pointer["files"][1]["filename"] = ".airllm-ref-" + "0" * 64

    with pytest.raises(PointerValidationError, match="layer-shard reference prefix"):
        ensure.validate_pointer(pointer)


# --- GC -----------------------------------------------------------------------------------------


def test_env_only_gc_reaps_token_and_sweep_collects_derived(env):
    prefix, model_dir, pointer = env
    derived = Path(_ensure(prefix, model_dir, pointer))

    assert gc.sweep(str(prefix)) == []  # live pointer holds the reference
    assert derived.is_dir()

    (model_dir / "conda-model.json").unlink()  # what pre-unlink does
    assert gc._main(["--env-only", str(prefix)]) == 0
    assert not model_dir.exists()
    assert (derived / paths.REF_NAME).stat().st_nlink == 1
    assert derived.is_dir()  # env-only never touches the cache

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
