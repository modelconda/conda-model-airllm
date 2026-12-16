# conda-model-airllm

The AirLLM adapter for [conda-model](https://github.com/modelconda/conda-model). It runs an AirLLM model that is too large for the GPU, loaded one layer at a time.

`conda-model-core` reads the installed model pointer, verifies the weights, and runs this adapter as
`python -I -m conda_model_airllm` in the model's environment. The adapter does the AirLLM-specific work and
reports progress and errors in the same format as every other engine.

Users don't install this package directly. The `airllm-engine` package in
[modelconda/recipes](https://github.com/modelconda/recipes) depends on it together with `airllm` and PyTorch, and
a model build that needs AirLLM depends on that engine.

## Develop

```bash
pixi run --locked --environment dev check
```

The tests stub airllm, so they run without a GPU or model weights. Until `conda-model-core` 0.2.0 is
released, the workspace installs it from the `modelconda/conda-model` repository.
