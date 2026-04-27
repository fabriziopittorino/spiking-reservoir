import torch
import numpy as np
from ..metrics import classification_metrics, confusion_metrics, confidence_metrics, continual_metrics


def evaluate_loop(model, x_batches, y_batches, seen_classes, old_classes, new_classes, newest_class=None, acc_matrix=None):
    model.eval()
    all_y, all_p, all_logits = [], [], []
    losses = []
    with torch.no_grad():
        for xb, yb in zip(x_batches, y_batches):
            out, _ = model(xb, return_states=False)
            m, _ = torch.max(out, dim=1)
            loss = torch.nn.functional.nll_loss(torch.nn.functional.log_softmax(m, dim=1), yb)
            losses.append(float(loss.item()))
            pred = torch.argmax(m, dim=1)
            all_y.append(yb.detach().cpu().numpy())
            all_p.append(pred.detach().cpu().numpy())
            all_logits.append(m.detach().cpu())
    y_true = np.concatenate(all_y) if all_y else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_p) if all_p else np.array([], dtype=np.int64)
    logits = torch.cat(all_logits, dim=0) if all_logits else torch.zeros((0, len(seen_classes)))
    cm = confusion_metrics(y_true, y_pred, seen_classes, old_classes, newest_class if newest_class is not None else -1)
    cls = classification_metrics(y_true, y_pred, seen_classes, old_classes, new_classes)
    conf = confidence_metrics(logits)
    cont = continual_metrics(acc_matrix or [], cls["old_class_accuracy"], cls["new_class_accuracy"])
    return {
        "loss_over_seen_classes": float(np.mean(losses)) if losses else 0.0,
        **cls,
        **cm,
        **conf,
        **cont,
    }

