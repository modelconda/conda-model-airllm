"""AirLLM adapter for conda-model packages.

Installed into an environment by ``airllm-engine``. The base runtime never imports this package:
it hands off to the ``conda-model-airllm`` console script (see ``cli``), which prepares the shared
layer-shard split (``layer_shards``) and generates in-process (``driver``).
"""
