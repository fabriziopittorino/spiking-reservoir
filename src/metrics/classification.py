import numpy as np


def _safe_mean(vals):
    vals = list(vals)
    return float(np.mean(vals)) if vals else 0.0


def classification_metrics(y_true, y_pred, seen_classes, old_classes=None, new_classes=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    seen = set(seen_classes)
    mask_seen = np.isin(y_true, list(seen))
    yt = y_true[mask_seen]
    yp = y_pred[mask_seen]
    overall = float((yt == yp).mean()) if len(yt) else 0.0

    per_class = {}
    for c in sorted(seen):
        m = yt == c
        per_class[int(c)] = float((yp[m] == yt[m]).mean()) if m.any() else 0.0

    old_acc = _safe_mean(per_class.get(int(c), 0.0) for c in (old_classes or []))
    new_acc = _safe_mean(per_class.get(int(c), 0.0) for c in (new_classes or []))
    macro = _safe_mean(per_class.values())

    # Balanced accuracy here equals macro per-class recall in single-label setting.
    balanced = macro
    return {
        "overall_seen_accuracy": overall,
        "old_class_accuracy": old_acc,
        "new_class_accuracy": new_acc,
        "macro_accuracy": macro,
        "balanced_accuracy": balanced,
        "per_class_accuracy": per_class,
    }

