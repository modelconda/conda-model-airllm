import io
import json
import re
from hashlib import sha256
from pathlib import Path

REVISION = "1" * 40
DIGEST = "2" * 64
ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")

# A stand-in Python-adapter engine. Runtime and front-end tests use it instead of a checked-in
# recipe descriptor, so they exercise the adapter protocol without depending on any real engine.
ADAPTER_ENGINE = "fake-engine"
ADAPTER_MODULE = "fake_adapter"
# The environment variable name the fake serve entry declares in ``auth.env``; never a credential.
ADAPTER_AUTH_ENV = "FAKE_ADAPTER_AUTH"


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def file_entry(filename, payload=None, *, revision=REVISION):
    return {
        "filename": filename,
        "source_url": f"https://example.invalid/{revision}/{filename}",
        "source_sha256": DIGEST if payload is None else sha256(payload).hexdigest(),
        "size_bytes": 4_683_074_240 if payload is None else len(payload),
    }


def pointer(files=None, **overrides):
    files = [file_entry("model.gguf")] if files is None else files
    result = {
        "schema_version": 2,
        "model_id": "example-model",
        "format": "gguf",
        "quant": "q4_k_m",
        "engine": "llamacpp-engine",
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": REVISION if files else "main",
        "weights_subpath": files[0]["filename"] if len(files) == 1 else "",
        "files": files,
    }
    result.update(overrides)
    return result


def adapter_serve_entry(module=ADAPTER_MODULE):
    """A decision serve entry in the shape the runtime requires for a Python adapter."""
    return {
        "binary": "${PYTHON}",
        "args": [
            "-I",
            "-m",
            module,
            "serve",
            "${PREFIX}",
            "${WEIGHTS}",
            "--host",
            "${HOST}",
            "--port",
            "${PORT}",
        ],
        "protocol": "systemone/v1",
        "endpoint": "/v1/systemone",
        "auth": {"env": ADAPTER_AUTH_ENV},
        "extra_args": False,
    }


def adapter_descriptor(*tasks, serve=None, module=ADAPTER_MODULE):
    """An engine descriptor that runs ``tasks`` through the generic Python-adapter runner."""
    return {
        "schema_version": 1,
        "engine": ADAPTER_ENGINE,
        "runtime": "fake adapter runtime",
        "module": module,
        "run": {task: "python" for task in tasks},
        "serve": serve or {},
    }


def install_descriptor(prefix, descriptor):
    """Write ``descriptor`` where the runtime looks for its engine's descriptor."""
    path = (
        Path(prefix)
        / "share"
        / "conda-model"
        / "engines"
        / descriptor["engine"]
        / "conda-model-engine.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(descriptor), encoding="utf-8")
    return path


def install_python(prefix):
    """A placeholder target-environment Python; the runtime only checks that it exists."""
    path = Path(prefix) / "bin" / "python"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    return path
