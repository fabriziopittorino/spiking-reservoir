import torch
from .evaluate import evaluate_loop
from .checkpointing import save_checkpoint
from ..logging import state_scalar_summaries, state_temporal_summaries, save_raw_traces


def run_incremental(model, optimizer, scheduler, cfg, data, logger, ckpt_dir, seen_classes, old_classes, new_class, accuracy_matrix):
    best_metric = -1.0
    best_path = None
    hist = []
    x_train, y_train = data["x_inc_train"], data["y_inc_train"]
    x_val, y_val = data["x_inc_val"], data["y_inc_val"]
    x_test, y_test = data["x_eval_test"], data["y_eval_test"]
    n_epochs = int(cfg["training"]["epochs_increment"])
    eval_every = int(cfg["logging"].get("eval_every", 1))
    diag_every = int(cfg["logging"].get("diagnostic_every_n_epochs", 5))
    trace_every = int(cfg["logging"].get("raw_trace_every_n_epochs", 25))
    confusion_so_far = []
    full_eval_history = []
    for ep in range(1, n_epochs + 1):
        model.train()
        losses = []
        last_states = None
        for xb, yb in zip(x_train, y_train):
            out, states = model(xb, return_states=True)
            m, _ = torch.max(out, dim=1)
            loss = torch.nn.functional.nll_loss(torch.nn.functional.log_softmax(m, dim=1), yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.item()))
            last_states = states
        if scheduler is not None:
            scheduler.step()
        metrics = {"epoch": ep, "train_loss": float(sum(losses) / max(len(losses), 1))}
        if last_states is not None:
            metrics.update(state_scalar_summaries(last_states))
        if ep % eval_every == 0:
            eval_metrics = evaluate_loop(model, x_test, y_test, seen_classes, old_classes, [new_class], new_class, accuracy_matrix)
            metrics.update({k: v for k, v in eval_metrics.items() if isinstance(v, (int, float))})
            full_eval_history.append({"epoch": ep, "eval": eval_metrics})
            logger.log_table_json(f"incremental_eval_epoch_{ep}", eval_metrics)
            confusion_so_far.append(eval_metrics.get("confusion_matrix", []))
            metric = float(eval_metrics["overall_seen_accuracy"])
            if metric >= best_metric:
                best_metric = metric
                best_path = save_checkpoint(
                    ckpt_dir / "best_incremental.pt", model, optimizer, scheduler, cfg,
                    cfg["continual"]["class_order"], seen_classes, {}, ep, metrics, accuracy_matrix=accuracy_matrix, confusion_matrices=confusion_so_far
                )
        if ep % diag_every == 0 and last_states is not None:
            logger.log_table_json(f"incremental_temporal_epoch_{ep}", state_temporal_summaries(last_states))
        if ep % trace_every == 0 and last_states is not None and len(x_train) > 0:
            logits, states = model(x_train[0], return_states=True)
            save_raw_traces(ckpt_dir / ".." / "traces" / f"incremental_epoch_{ep}.json", x_train[0], states, logits[:, -1], y_train[0], "incremental", ep)
        logger.log_scalars(metrics, step=ep, prefix="incremental/")
        hist.append(metrics)
    last_path = save_checkpoint(
        ckpt_dir / "last_incremental.pt", model, optimizer, scheduler, cfg,
        cfg["continual"]["class_order"], seen_classes, {}, n_epochs, hist[-1] if hist else {},
        accuracy_matrix=accuracy_matrix, confusion_matrices=confusion_so_far
    )
    return {
        "history": hist,
        "full_eval_history": full_eval_history,
        "best_path": str(best_path) if best_path else None,
        "last_path": str(last_path),
    }

