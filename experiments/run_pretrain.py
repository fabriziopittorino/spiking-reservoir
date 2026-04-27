import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config, dump_resolved_config, set_seed, gather_provenance
from src.data import build_data_dict, dataset_manifest, get_shd_dataset
from src.logging import ExperimentLogger
from src.architectures import build_architecture
from src.training.pretrain_loop import run_pretrain


def derive_old_classes(cfg):
    removed_class = int(cfg["continual"]["removed_class"])
    class_order = [int(c) for c in cfg["continual"]["class_order"]]
    initial_classes = int(cfg["continual"]["initial_classes"])
    old_classes = [c for c in class_order if c != removed_class][:initial_classes]
    if len(old_classes) != initial_classes:
        raise ValueError(
            f"Expected {initial_classes} pretrain classes, got {len(old_classes)}. "
            "Check continual.class_order and continual.removed_class."
        )
    return old_classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "pretrain19.yaml"))
    ap.add_argument("--output", default=str(ROOT / "outputs" / "pretrain_only"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    protocol = cfg.get("continual", {}).get("protocol", "")
    if protocol not in {"pretrain_only", "class_incremental"}:
        raise ValueError(
            f"run_pretrain.py expects a pretraining config. "
            f"Got continual.protocol={protocol!r}. "
            f"Use configs/pretrain19.yaml (or set protocol to pretrain_only)."
        )
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    dump_resolved_config(cfg, out)
    set_seed(int(cfg["dataset"]["split_seed"]))
    get_shd_dataset(cfg["dataset"]["data_root"], cfg["dataset"]["cache_subdir"])
    data = build_data_dict(cfg)
    model = build_architecture(cfg)
    opt = __import__("torch").optim.Adamax([p for p in model.parameters() if p.requires_grad], lr=float(cfg["training"]["lr_pretrain"]))
    logger = ExperimentLogger(cfg, out / "logs")
    old_classes = derive_old_classes(cfg)
    results = run_pretrain(model, opt, None, cfg, data, logger, out / "checkpoints", old_classes, old_classes)
    man = dataset_manifest(data["train_h5_path"], data["test_h5_path"])
    with open(out / "provenance.json", "w", encoding="utf-8") as f:
        json.dump(gather_provenance(cfg, ROOT, man, checkpoint_path=results.get("best_path")), f, indent=2)
    with open(out / "sample_accounting.json", "w", encoding="utf-8") as f:
        json.dump(data.get("sample_accounting", {}), f, indent=2)
    result_payload = {
        "class_order": [int(c) for c in cfg["continual"]["class_order"]],
        "removed_class": int(cfg["continual"]["removed_class"]),
        "old_classes": old_classes,
        "sample_accounting_json": str(out / "sample_accounting.json"),
        **results,
    }
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    print("Pretrain sample accounting:", data.get("sample_accounting", {}))
    logger.close()


if __name__ == "__main__":
    main()

