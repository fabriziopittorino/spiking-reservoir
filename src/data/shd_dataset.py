import numpy as np
import torch
import h5py


class SHDDataset:
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path


def build_dense_batches_from_indices(h5file, indices, cfg, return_stats=False):
    x_batches, y_batches = [], []
    units_all = h5file["spikes"]["units"]
    times_all = h5file["spikes"]["times"]
    labels_all = h5file["labels"]
    bsz = int(cfg["training"]["batch_size"])
    t_steps = int(cfg["dataset"]["n_time_steps"])
    n_inputs = int(cfg["dataset"]["n_inputs"])
    max_time = float(cfg["dataset"]["max_time"])
    for start in range(0, len(indices), bsz):
        chunk = indices[start:start + bsz]
        xb = torch.zeros((len(chunk), t_steps, n_inputs), dtype=torch.float32)
        yb = torch.zeros((len(chunk),), dtype=torch.long)
        for bi, sample_idx in enumerate(chunk):
            yb[bi] = int(labels_all[sample_idx])
            units = np.array(units_all[sample_idx], dtype=np.int64)
            times = np.array(times_all[sample_idx], dtype=np.float32)
            bins = np.floor((times / max_time) * t_steps).astype(np.int64)
            bins = np.clip(bins, 0, t_steps - 1)
            valid = (units >= 0) & (units < n_inputs)
            xb[bi, bins[valid], units[valid]] = 1.0
        x_batches.append(xb)
        y_batches.append(yb)
    if not return_stats:
        return x_batches, y_batches

    total_samples = int(len(indices))
    full_batches = int(total_samples // bsz) if bsz > 0 else 0
    final_batch_size = int(total_samples % bsz) if bsz > 0 else 0
    if total_samples > 0 and final_batch_size == 0:
        final_batch_size = int(bsz)
    stats = {
        "total_samples": total_samples,
        "batch_size": int(bsz),
        "num_batches": int(len(x_batches)),
        "num_full_batches": full_batches,
        "final_batch_size": final_batch_size,
        "dropped_samples": 0,
    }
    return x_batches, y_batches, stats

