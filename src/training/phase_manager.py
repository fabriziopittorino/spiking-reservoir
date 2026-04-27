from pathlib import Path
import torch
from .pretrain_loop import run_pretrain
from .incremental_loop import run_incremental
from .checkpointing import save_checkpoint
from .evaluate import evaluate_loop
from ..architectures import build_architecture


def _make_optimizer(cfg, model, phase):
    lr = float(cfg["training"]["lr_pretrain"] if phase == "pretrain" else cfg["training"]["lr_increment"])
    name = cfg["training"].get("optimizer", "Adamax").lower()
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=lr), None
    return torch.optim.Adamax(params, lr=lr), None


def _expand_for_increment(model, new_class):
    # explicit phase transition hook: currently no structural change needed.
    return model


def run_pipeline(cfg, data_dict, logger, outputs_dir):
    outputs_dir = Path(outputs_dir)
    ckpt_dir = outputs_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = build_architecture(cfg)
    optimizer, scheduler = _make_optimizer(cfg, model, "pretrain")
    seen_classes = list(range(int(cfg["continual"]["initial_classes"])))
    old_classes = list(seen_classes)
    accuracy_matrix = []

    init_ckpt = save_checkpoint(
        ckpt_dir / "initial_random.pt", model, optimizer, scheduler, cfg,
        cfg["continual"]["class_order"], seen_classes, {}, 0, {"event": "initial_random"}
    )

    pre = run_pretrain(model, optimizer, scheduler, cfg, data_dict, logger, ckpt_dir, seen_classes, old_classes)

    model = _expand_for_increment(model, int(cfg["continual"]["removed_class"]))
    expanded_ckpt = save_checkpoint(
        ckpt_dir / "expanded_before_increment.pt", model, optimizer, scheduler, cfg,
        cfg["continual"]["class_order"], seen_classes + [int(cfg["continual"]["removed_class"])], {}, 0, {"event": "expanded_before_increment"}
    )

    seen_classes = seen_classes + [int(cfg["continual"]["removed_class"])]
    optimizer_inc, scheduler_inc = _make_optimizer(cfg, model, "increment")
    inc = run_incremental(
        model, optimizer_inc, scheduler_inc, cfg, data_dict, logger, ckpt_dir,
        seen_classes=seen_classes,
        old_classes=old_classes,
        new_class=int(cfg["continual"]["removed_class"]),
        accuracy_matrix=accuracy_matrix,
    )

    final_eval = evaluate_loop(
        model,
        data_dict["x_eval_test"],
        data_dict["y_eval_test"],
        seen_classes,
        old_classes,
        [int(cfg["continual"]["removed_class"])],
        int(cfg["continual"]["removed_class"]),
        accuracy_matrix,
    )
    return {
        "initial_checkpoint": str(init_ckpt),
        "expanded_checkpoint": str(expanded_ckpt),
        "pretrain": pre,
        "incremental": inc,
        "final_eval": final_eval,
    }

