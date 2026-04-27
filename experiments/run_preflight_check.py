import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config, set_seed
from src.data import build_data_dict, get_shd_dataset
from src.architectures import build_architecture
from src.training.checkpointing import load_checkpoint
from experiments.run_incremental import resolve_checkpoint_path, validate_checkpoint_payload


def _resolve_optional_checkpoint(cfg, cli_pretrained):
    raw = cli_pretrained or cfg.get("continual", {}).get("pretrained_checkpoint")
    if not raw:
        return None
    return resolve_checkpoint_path(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "naive_icl.yaml"))
    ap.add_argument("--output", default=str(ROOT / "outputs" / "preflight"))
    ap.add_argument("--pretrained", default=None)
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    set_seed(int(cfg["dataset"]["split_seed"]))

    get_shd_dataset(cfg["dataset"]["data_root"], cfg["dataset"]["cache_subdir"])

    data = build_data_dict(cfg)
    sample_accounting = data.get("sample_accounting", {})
    batch_sections = sample_accounting.get("batch_accounting", {})
    nonzero_drops = {
        k: int(v.get("dropped_samples", 0))
        for k, v in batch_sections.items()
        if int(v.get("dropped_samples", 0)) != 0
    }

    split_pass = len(nonzero_drops) == 0
    split_message = "PASS: split assertions and batch accounting checks succeeded."
    if not split_pass:
        split_message = f"FAIL: non-zero dropped_samples detected: {nonzero_drops}"

    ckpt_path = _resolve_optional_checkpoint(cfg, args.pretrained)
    checkpoint_pass = None
    checkpoint_message = "SKIP: no pretrained checkpoint requested for validation."
    if ckpt_path is not None:
        if not ckpt_path.exists():
            checkpoint_pass = False
            checkpoint_message = f"FAIL: checkpoint not found at {ckpt_path}"
        else:
            model = build_architecture(cfg)
            payload = load_checkpoint(ckpt_path, model, optimizer=None, scheduler=None)
            validate_checkpoint_payload(payload, cfg)
            checkpoint_pass = True
            checkpoint_message = f"PASS: checkpoint is present and compatible ({ckpt_path})"

    report = {
        "config_path": str(args.config),
        "removed_class": int(cfg["continual"]["removed_class"]),
        "class_order": [int(c) for c in cfg["continual"]["class_order"]],
        "split_check": {"pass": split_pass, "message": split_message},
        "checkpoint_check": {"pass": checkpoint_pass, "message": checkpoint_message},
        "sample_accounting": sample_accounting,
    }

    with open(out / "preflight_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(split_message)
    print(checkpoint_message)
    print("Saved:", out / "preflight_report.json")


if __name__ == "__main__":
    main()
