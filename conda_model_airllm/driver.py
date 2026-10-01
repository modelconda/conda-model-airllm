"""AirLLM, driven in-process: load (splitting on a first run), generate, and report progress.

``weights`` is the verified local checkout (AirLLM treats a dir holding
``model.safetensors[.index.json]`` as local), ``layer_shards_saving_path`` keeps the split out of
that dir, and ``delete_original`` is never passed -- the verified weights are package-managed and
must stay intact. torch, transformers and AirLLM are imported lazily, inside ``load``, so the
caller can draw its status line first.

Output. stdout carries ONLY the completion (the caller prints it). By default AirLLM's own prints
go to /dev/null (``engine_output``) and its per-token ``tqdm`` bars are replaced by the caller's
``progress.StatusLine``, redrawn in place on a terminal:

    ⠸ tinyllama-1.1b  token 8             ▰▰▰▰▰▰▱▱▱▱  layer 14/22 · 2.2 s/tok · 15s

followed by a persistent summary (``✓ tinyllama-1.1b  22 tokens in 49s · 2.2 s/tok``); off a
terminal only the summaries print. ``CONDA_MODEL_VERBOSE=1`` restores AirLLM's raw output instead
(stdout -> stderr, no line). The hooks lean on AirLLM internals and each degrades to "field
omitted" when absent:

* macOS (MLX class): module-global ``tqdm(..., desc='running layers')`` per token -> layer i/n
* linux (torch class): ``model.load_layer_to_cpu`` per layer; HF ``generate(streamer=)`` per token
* split (``airllm.utils``): module-global ``tqdm(layers)`` -> splitting i/n
"""

from __future__ import annotations

import contextlib
import os
import sys
import time
from typing import TYPE_CHECKING

from conda_model_runtime.progress import fmt_elapsed

if TYPE_CHECKING:
    from collections.abc import Iterator

    from conda_model_runtime.progress import StatusLine

MAX_NEW_TOKENS = 256
# AirLLM modules whose module-global `tqdm` is replaced by `QuietTqdm` (see the module docstring).
_TQDM_MODULES = ("airllm.airllm_llama_mlx", "airllm.utils")


def prepare_environment(verbose: bool) -> None:
    """Hard-offline Hugging Face settings: the verified local weights are the only source.

    Must run before transformers or AirLLM is imported, because both read these at import time.
    """
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    if not verbose:
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


@contextlib.contextmanager
def engine_output(verbose: bool) -> Iterator[None]:
    """Keep AirLLM's prints off stdout: discarded by default, sent to stderr when verbose."""
    if verbose:
        with contextlib.redirect_stdout(sys.stderr):
            yield
        return
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        yield


class Progress:
    """AirLLM's phase and position, rendered onto the caller's status line."""

    def __init__(self, line: StatusLine, started: float) -> None:
        self.line = line
        self.started = started
        self.phase = "starting"
        self.phase_start = started
        self.gen_start: float | None = None
        self.last_token_at: float | None = None
        self.tokens = 0
        self.layer: int | None = None
        self.layers: int | None = None

    def enter(self, phase: str) -> None:
        self.phase = phase
        self.phase_start = time.monotonic()
        self.layer = self.layers = None
        self.show(force=True)

    def show(self, force: bool = False) -> None:
        line = self.line
        if self.phase == "split":
            if self.layers:
                line.set(
                    "splitting layers",
                    done=self.layer or 0,
                    total=self.layers,
                    detail=f"{self.layer or 0}/{self.layers} · one-time",
                    since=self.phase_start,
                    force=force,
                )
            else:
                line.set(
                    "splitting layers",
                    detail="one-time",
                    since=self.phase_start,
                    force=force,
                )
        elif self.phase == "loading":
            line.set("loading model…", since=self.started, force=force)
        elif self.phase == "generate":
            parts = []
            layer = None
            if self.layers:
                layer = min(self.layer or 0, self.layers)
                parts.append(f"layer {layer}/{self.layers}")
            if self.tokens and self.gen_start is not None:
                rate = (self.last_token_at - self.gen_start) / self.tokens
                parts.append(f"{rate:.1f} s/tok")
            else:
                parts.append("— s/tok")
            line.set(
                f"token {self.tokens + 1}",
                done=layer,
                total=self.layers,
                detail=" · ".join(parts),
                since=self.gen_start,
                force=force,
            )

    def set_layer(self, index: int, total: int | None) -> None:
        self.layer, self.layers = index, total
        # Always show a pass starting and finishing; throttle the steps in between.
        self.show(force=index <= 1 or index == total)

    def split_done(self) -> None:
        """Leave the split phase: a persistent ``✓ … split`` summary, then ``loading``."""
        if self.phase != "split":
            return
        took = fmt_elapsed(time.monotonic() - self.phase_start)
        if self.layers:
            self.line.finish(f"split {self.layers} layers in {took} · one-time")
        else:
            self.line.finish(f"split in {took} · one-time")
        self.line.start()
        self.enter("loading")

    def generating(self) -> None:
        self.phase = "generate"
        self.gen_start = self.last_token_at = time.monotonic()
        self.layer = self.layers = None
        self.show(force=True)

    def token(self) -> None:
        self.tokens += 1
        self.last_token_at = time.monotonic()
        self.layer = 0
        self.show(force=True)

    def finish(self) -> None:
        end = self.last_token_at or time.monotonic()
        took_s = end - (self.gen_start or self.started)
        took = fmt_elapsed(took_s)
        if not self.tokens:
            self.line.finish(f"0 tokens in {took}")
            return
        self.line.finish(
            f"{self.tokens} tokens in {took} · {took_s / self.tokens:.1f} s/tok"
        )


def quiet_tqdm(progress: Progress) -> type:
    """A stand-in for ``tqdm.tqdm`` inside AirLLM: iterates, reports position, draws nothing."""

    class QuietTqdm:
        def __init__(self, iterable=None, desc=None, total=None, **kwargs):
            self.iterable = iterable
            self.desc = desc or ""
            if total is None and iterable is not None and hasattr(iterable, "__len__"):
                total = len(iterable)
            self.total = total
            self.n = 0

        def _report(self):
            if self.desc.startswith("running layers") or progress.phase == "split":
                progress.set_layer(self.n, self.total)

        def __iter__(self):
            self._report()
            for item in self.iterable:
                yield item
                self.n += 1
                self._report()
            progress.split_done()  # the split loop ending is the split finishing

        def __len__(self):
            return self.total or 0

        def update(self, n=1):
            self.n += n
            self._report()

        def set_description(self, desc=None, refresh=True):
            self.desc = desc or ""

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return QuietTqdm


class TokenStreamer:
    """Duck-typed HF streamer: ``generate()`` calls ``put()`` with the prompt first, then per token."""

    def __init__(self, progress: Progress) -> None:
        self.progress = progress
        self.seen_prompt = False

    def put(self, value) -> None:
        if not self.seen_prompt:
            self.seen_prompt = True
            return
        self.progress.token()

    def end(self) -> None:
        pass


def load(weights: str, shards: str, progress: Progress, verbose: bool, split: bool):
    """Construct the AirLLM model; when ``split``, this is also what produces the layer split.

    Returns ``(model, device)``. Call inside ``engine_output``.
    """
    import torch
    from airllm import AutoModel

    if not verbose:
        quiet = quiet_tqdm(progress)
        for name in _TQDM_MODULES:
            module = sys.modules.get(name)
            if module is not None and hasattr(module, "tqdm"):
                module.tqdm = quiet
    progress.enter("split" if split else "loading")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(
        weights, layer_shards_saving_path=shards, device=device
    )
    progress.split_done()  # no-op when the split hook already reported it
    return model, device


def generate(
    model, device: str, weights: str, prompt: str, progress: Progress, verbose: bool
) -> str:
    """Generate one completion for ``prompt`` and return only the new text."""
    tok = model.tokenizer
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    else:
        ids = tok(prompt, return_tensors="pt")["input_ids"]
    progress.generating()
    if sys.platform == "darwin":
        # AirLLM's MLX class: a token generator with no EOS handling of its own.
        import mlx.core as mx
        from transformers import GenerationConfig

        eos = GenerationConfig.from_pretrained(weights).eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
        tokens = []
        for step in model.model_generate(mx.array(ids.numpy()), temperature=0):
            token = step.item()
            if token in eos:
                break
            tokens.append(token)
            progress.token()
            if len(tokens) >= MAX_NEW_TOKENS:
                break
        return tok.decode(tokens, skip_special_tokens=True)
    options = {}
    if not verbose:
        options["streamer"] = TokenStreamer(progress)
        load_layer = getattr(model, "load_layer_to_cpu", None)
        names = getattr(model, "layer_names", None)
        if callable(load_layer) and names:
            total = len(names)

            def counted(layer_name, _load=load_layer, _total=total):
                progress.set_layer((progress.layer or 0) + 1, _total)
                return _load(layer_name)

            model.load_layer_to_cpu = counted
    result = model.generate(
        ids.to(device),
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
        return_dict_in_generate=True,
        **options,
    )
    sequences = getattr(result, "sequences", result)
    return tok.decode(sequences[0][ids.shape[1] :], skip_special_tokens=True)
