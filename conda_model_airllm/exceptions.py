"""Errors raised by the AirLLM adapter."""

from conda_model_runtime.exceptions import ModelMaterializationError


class LayerShardError(ModelMaterializationError):
    """AirLLM layer shards could not be prepared (lock failure, corrupt marker, missing AirLLM)."""
