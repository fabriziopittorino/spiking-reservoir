import numpy as np
import torch


def confidence_metrics(logits):
    if isinstance(logits, np.ndarray):
        logits = torch.tensor(logits)
    probs = torch.softmax(logits, dim=-1)
    conf = probs.max(dim=-1).values
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    return {
        "mean_confidence": float(conf.mean().item()),
        "prediction_entropy": float(entropy.mean().item()),
    }

