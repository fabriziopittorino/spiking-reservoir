from pathlib import Path
import torch
import json
from ..utils import get_seed_states


def save_checkpoint(path, model, optimizer, scheduler, cfg, class_order, seen_classes, label_mapping, epoch, metrics, accuracy_matrix=None, confusion_matrices=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "config": cfg,
        "class_order": class_order,
        "removed_class": int(cfg.get("continual", {}).get("removed_class", -1)),
        "seen_classes": list(seen_classes),
        "label_mapping": label_mapping,
        "epoch": epoch,
        "metrics": metrics,
        "seed_states": get_seed_states(),
        "accuracy_matrix": accuracy_matrix or [],
        "confusion_matrices": confusion_matrices or [],
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    return payload


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

