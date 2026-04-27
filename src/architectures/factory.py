# This file is a simple "model selector".
# It reads the architecture name from the config and returns the right model
# class (recurrent, feedforward, or reservoir).
# In short: one place decides which network to build.
from .recurrent import RecurrentSNN
from .feedforward import FeedforwardSNN
from .reservoir import ReservoirSNN


def build_architecture(cfg):
    name = cfg["model"].get("architecture", "recurrent").lower()
    if name in {"recurrent", "recurrent_snn"}:
        return RecurrentSNN(cfg)
    if name in {"feedforward", "feedforward_snn"}:
        return FeedforwardSNN(cfg)
    if name in {"reservoir", "reservoir_snn"}:
        return ReservoirSNN(cfg)
    raise ValueError(f"Unknown architecture: {name}")

