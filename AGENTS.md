# AGENTS.md

Guidance for AI agents working in this repository.

This is an engine adapter. It depends on `conda-model-core >=0.2,<0.3` and imports only the names
listed as stable for 0.2 in conda-model's
[how it works](https://modelconda.github.io/conda-model/how-it-works/#where-the-code-lives-and-the-plugincore-split).
Anything else in core may change in a patch release.

Core never imports this package. It runs it as `python -I -m conda_model_airllm` through the engine descriptor
in the `airllm-engine` recipe, so the module's command line is the interface. Keep it compatible,
or change the descriptor and the recipe in `modelconda/recipes` together.

Model files arrive through the pointer and are verified before the adapter sees them. Never load
Python code from model files.

`tests/helpers.py` and `tests/conftest.py` are copied from `modelconda/conda-model-core`. Update them from
there instead of editing them here.

Run `pixi run --locked --environment dev check` before every commit.
