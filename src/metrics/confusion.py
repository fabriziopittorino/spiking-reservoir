import numpy as np


def confusion_matrix(y_true, y_pred, classes):
    cls = list(classes)
    idx = {c: i for i, c in enumerate(cls)}
    cm = np.zeros((len(cls), len(cls)), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1
    return cm


def confusion_metrics(y_true, y_pred, classes, old_classes, newest_class):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, classes)

    old_mask = np.isin(y_true, list(old_classes))
    new_mask = y_true == newest_class
    old_pred_new = float((y_pred[old_mask] == newest_class).mean()) if old_mask.any() else 0.0
    new_pred_old = float(np.isin(y_pred[new_mask], list(old_classes)).mean()) if new_mask.any() else 0.0
    new_class_bias = old_pred_new
    return {
        "confusion_matrix": cm.tolist(),
        "old_samples_predicted_as_new": old_pred_new,
        "new_samples_predicted_as_old": new_pred_old,
        "new_class_bias": new_class_bias,
    }

