import torch
from .evaluate import evaluate_loop
from .checkpointing import save_checkpoint
from ..logging import state_scalar_summaries, state_temporal_summaries, save_raw_traces


def run_pretrain(model, optimizer, scheduler, cfg, data, logger, ckpt_dir, seen_classes, old_classes):
    best_metric = -1.0
    best_path = None
    hist = []
    x_train, y_train = data["x_pre_train"], data["y_pre_train"]
    x_val, y_val = data["x_pre_val"], data["y_pre_val"]
    x_test, y_test = data["x_pre_test"], data["y_pre_test"]
    n_epochs = int(cfg["training"]["epochs_pretrain"])
    eval_every = int(cfg["logging"].get("eval_every", 1))
    diag_every = int(cfg["logging"].get("diagnostic_every_n_epochs", 5))
    trace_every = int(cfg["logging"].get("raw_trace_every_n_epochs", 25))
    full_eval_history = []
    for ep in range(1, n_epochs + 1):
        model.train()
        losses = []
        last_states = None
        for xb, yb in zip(x_train, y_train):
            out, states = model(xb, return_states=True)
            m, _ = torch.max(out, dim=1)
            loss = torch.nn.functional.nll_loss(torch.nn.functional.log_softmax(m, dim=1), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            last_states = states
        if scheduler is not None:
            scheduler.step()
        epoch_metrics = {"epoch": ep, "train_loss": float(sum(losses) / max(len(losses), 1))}
        if last_states is not None:
            epoch_metrics.update(state_scalar_summaries(last_states))
        if ep % eval_every == 0:
            val_metrics = evaluate_loop(model, x_val, y_val, seen_classes, old_classes, [], None, [])
            test_metrics = evaluate_loop(model, x_test, y_test, seen_classes, old_classes, [], None, [])
            epoch_metrics.update({f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))})
            epoch_metrics.update({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
            full_eval_history.append({
                "epoch": ep,
                "val": val_metrics,
                "test": test_metrics,
            })
            logger.log_table_json(f"pretrain_eval_epoch_{ep}", {"val": val_metrics, "test": test_metrics})
            metric = float(val_metrics["overall_seen_accuracy"])
            if metric >= best_metric:
                best_metric = metric
                best_path = save_checkpoint(
                    ckpt_dir / "best_pretrain.pt", model, optimizer, scheduler, cfg,
                    cfg["continual"]["class_order"], seen_classes, {}, ep, epoch_metrics
                )
        if ep % diag_every == 0 and last_states is not None:
            logger.log_table_json(f"pretrain_temporal_epoch_{ep}", state_temporal_summaries(last_states))
        if ep % trace_every == 0 and last_states is not None and len(x_train) > 0:
            logits, states = model(x_train[0], return_states=True)
            save_raw_traces(ckpt_dir / ".." / "traces" / f"pretrain_epoch_{ep}.json", x_train[0], states, logits[:, -1], y_train[0], "pretrain", ep)
        logger.log_scalars(epoch_metrics, step=ep, prefix="pretrain/")
        hist.append(epoch_metrics)
    last_path = save_checkpoint(
        ckpt_dir / "last_pretrain.pt", model, optimizer, scheduler, cfg,
        cfg["continual"]["class_order"], seen_classes, {}, n_epochs, hist[-1] if hist else {}
    )
    return {
        "history": hist,
        "full_eval_history": full_eval_history,
        "best_path": str(best_path) if best_path else None,
        "last_path": str(last_path),
    }

