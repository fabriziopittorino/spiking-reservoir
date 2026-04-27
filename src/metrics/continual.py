import numpy as np


def forgetting_from_matrix(acc_matrix):
    # acc_matrix[t, c]: accuracy on class c after increment t
    a = np.asarray(acc_matrix, dtype=float)
    if a.size == 0:
        return {"forgetting": 0.0, "forgetting_per_class": {}}
    max_past = np.maximum.accumulate(a, axis=0)
    final = a[-1]
    fpc = np.maximum(max_past[-1] - final, 0.0)
    return {
        "forgetting": float(np.mean(fpc)),
        "forgetting_per_class": {int(i): float(v) for i, v in enumerate(fpc)},
    }


def continual_metrics(acc_matrix, old_class_acc, new_class_acc):
    f = forgetting_from_matrix(acc_matrix)
    stability_plasticity_gap = float(old_class_acc - new_class_acc)
    return {
        **f,
        "plasticity_new_class_accuracy": float(new_class_acc),
        "stability_plasticity_gap": stability_plasticity_gap,
        "accuracy_matrix": np.asarray(acc_matrix).tolist(),
    }

