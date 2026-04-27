import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from src.utils import load_config, dump_resolved_config, set_seed, gather_provenance
from src.data import build_data_dict, dataset_manifest, get_shd_dataset
from src.logging import ExperimentLogger
from src.architectures import build_architecture
from src.training.incremental_loop import run_incremental
from src.training.checkpointing import load_checkpoint


def resolve_checkpoint_path(raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (ROOT / p).resolve()


def _readout_shape_from_state_dict(state_dict):
    for key in ("w_out", "out.weight", "readout.weight"):
        tensor = state_dict.get(key)
        if tensor is not None and getattr(tensor, "ndim", 0) == 2:
            # Stored as [in, out] or [out, in], depending on module style.
            return tuple(int(d) for d in tensor.shape), key
    return None, None


def validate_checkpoint_payload(payload, cfg):
    ckpt_class_order = [int(c) for c in payload.get("class_order", [])]
    cfg_class_order = [int(c) for c in cfg["continual"]["class_order"]]
    if ckpt_class_order and ckpt_class_order != cfg_class_order:
        raise ValueError(
            "Checkpoint class_order mismatch. "
            f"checkpoint={ckpt_class_order}, config={cfg_class_order}"
        )

    ckpt_removed = payload.get("removed_class", payload.get("config", {}).get("continual", {}).get("removed_class"))
    cfg_removed = int(cfg["continual"]["removed_class"])
    if ckpt_removed is not None and int(ckpt_removed) != cfg_removed:
        raise ValueError(
            "Checkpoint removed_class mismatch. "
            f"checkpoint={ckpt_removed}, config={cfg_removed}"
        )

    expected_out = int(cfg["model"]["output_size_total"])
    state_dict = payload.get("model_state_dict", {})
    readout_shape, readout_key = _readout_shape_from_state_dict(state_dict)
    if readout_shape is None:
        raise ValueError(
            "Checkpoint compatibility check failed: missing known readout tensor key "
            "(expected one of: w_out, out.weight, readout.weight)."
        )
    if expected_out not in readout_shape:
        raise ValueError(
            "Checkpoint readout shape incompatible with configured output_size_total. "
            f"tensor={readout_key}, shape={readout_shape}, expected_output_size={expected_out}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "naive_icl.yaml"))
    ap.add_argument("--output", default=str(ROOT / "outputs" / "incremental_only"))
    ap.add_argument("--pretrained", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    protocol = cfg.get("continual", {}).get("protocol", "")
    if protocol not in {"class_incremental_naive_only", "class_incremental"}:
        raise ValueError(
            f"run_incremental.py expects an incremental config. "
            f"Got continual.protocol={protocol!r}. "
            f"Use configs/naive_icl.yaml (or set protocol to class_incremental_naive_only)."
        )
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    dump_resolved_config(cfg, out)
    set_seed(int(cfg["dataset"]["split_seed"]))
    get_shd_dataset(cfg["dataset"]["data_root"], cfg["dataset"]["cache_subdir"])
    data = build_data_dict(cfg)
    model = build_architecture(cfg)
    opt = torch.optim.Adamax([p for p in model.parameters() if p.requires_grad], lr=float(cfg["training"]["lr_increment"]))
    pretrained_ckpt = args.pretrained or cfg.get("continual", {}).get("pretrained_checkpoint")
    if not pretrained_ckpt:
        raise ValueError(
            "Missing pretrained checkpoint. Provide --pretrained or set "
            "continual.pretrained_checkpoint in config."
        )
    pretrained_ckpt_path = resolve_checkpoint_path(pretrained_ckpt)
    if not pretrained_ckpt_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found at {pretrained_ckpt_path}. "
            "Provide --pretrained with a valid path or fix continual.pretrained_checkpoint."
        )
    payload = load_checkpoint(pretrained_ckpt_path, model, optimizer=None, scheduler=None)
    validate_checkpoint_payload(payload, cfg)
    logger = ExperimentLogger(cfg, out / "logs")
    removed_class = int(cfg["continual"]["removed_class"])
    class_order = [int(c) for c in cfg["continual"]["class_order"]]
    initial_classes = int(cfg["continual"]["initial_classes"])
    old = [c for c in class_order if c != removed_class][:initial_classes]
    if len(old) != initial_classes:
        raise ValueError(
            f"Expected {initial_classes} old classes, got {len(old)}. "
            "Check continual.class_order and continual.removed_class."
        )
    seen = old + [removed_class]
    results = run_incremental(model, opt, None, cfg, data, logger, out / "checkpoints", seen, old, removed_class, [])
    man = dataset_manifest(data["train_h5_path"], data["test_h5_path"])
    with open(out / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(gather_provenance(cfg, ROOT, man, checkpoint_path=results.get("best_path")), f, indent=2)
    with open(out / "sample_accounting.json", "w", encoding="utf-8") as f:
        json.dump(data.get("sample_accounting", {}), f, indent=2)
    result_payload = {
        "class_order": [int(c) for c in cfg["continual"]["class_order"]],
        "removed_class": removed_class,
        "old_classes": old,
        "seen_classes": seen,
        "loaded_pretrained_checkpoint": str(pretrained_ckpt_path),
        "sample_accounting_json": str(out / "sample_accounting.json"),
        **results,
    }
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    print("Incremental sample accounting:", data.get("sample_accounting", {}))
    logger.close()


if __name__ == "__main__":
    main()

