from pathlib import Path
import hashlib
import json
import numpy as np
import h5py
from .splits import build_class_incremental_splits
from .shd_dataset import build_dense_batches_from_indices


def resolve_dataset_file(data_root, cache_subdir, filename):
    cands = [Path(data_root), Path("/tmp/.data-cache")]
    for root in cands:
        p = root / cache_subdir / filename
        if p.exists():
            return p
    raise FileNotFoundError(filename)


def build_data_dict(cfg):
    ds = cfg["dataset"]
    train_h5 = resolve_dataset_file(ds["data_root"], ds["cache_subdir"], "shd_train.h5")
    test_h5 = resolve_dataset_file(ds["data_root"], ds["cache_subdir"], "shd_test.h5")
    with h5py.File(train_h5, "r") as f_train, h5py.File(test_h5, "r") as f_test:
        y_train = np.array(f_train["labels"], dtype=np.int64)
        y_test = np.array(f_test["labels"], dtype=np.int64)
        splits = build_class_incremental_splits(
            y_train,
            y_test,
            removed_class=int(cfg["continual"]["removed_class"]),
            seed=int(ds["split_seed"]),
            pretrain_val_fraction=float(cfg["continual"].get("pretrain_val_fraction", 0.1)),
            removed_val_fraction=float(cfg["continual"].get("removed_val_fraction", 0.2)),
        )
        x_pre_train, y_pre_train, pre_train_stats = build_dense_batches_from_indices(
            f_train, splits["pretrain_train"], cfg, return_stats=True
        )
        x_pre_val, y_pre_val, pre_val_stats = build_dense_batches_from_indices(
            f_train, splits["pretrain_val"], cfg, return_stats=True
        )
        x_pre_test, y_pre_test, pre_test_stats = build_dense_batches_from_indices(
            f_test, splits["pretrain_test"], cfg, return_stats=True
        )
        x_inc_train, y_inc_train, inc_train_stats = build_dense_batches_from_indices(
            f_train, splits["removed_train"], cfg, return_stats=True
        )
        x_inc_val, y_inc_val, inc_val_stats = build_dense_batches_from_indices(
            f_train, splits["removed_val"], cfg, return_stats=True
        )
        x_inc_test, y_inc_test, inc_test_stats = build_dense_batches_from_indices(
            f_test, splits["removed_test"], cfg, return_stats=True
        )

    split_summary = {
        k: int(len(v))
        for k, v in splits.items()
    }
    split_hash = hashlib.sha256(
        json.dumps({k: list(v) for k, v in splits.items()}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    sample_accounting = {
        "split_counts": split_summary,
        "split_indices_hash": split_hash,
        "batch_accounting": {
            "pretrain_train": pre_train_stats,
            "pretrain_val": pre_val_stats,
            "pretrain_test": pre_test_stats,
            "removed_train": inc_train_stats,
            "removed_val": inc_val_stats,
            "removed_test": inc_test_stats,
        },
    }

    return {
        "train_h5_path": str(train_h5),
        "test_h5_path": str(test_h5),
        "splits": splits,
        "sample_accounting": sample_accounting,
        "x_pre_train": x_pre_train, "y_pre_train": y_pre_train,
        "x_pre_val": x_pre_val, "y_pre_val": y_pre_val,
        "x_pre_test": x_pre_test, "y_pre_test": y_pre_test,
        "x_inc_train": x_inc_train, "y_inc_train": y_inc_train,
        "x_inc_val": x_inc_val, "y_inc_val": y_inc_val,
        "x_inc_test": x_inc_test, "y_inc_test": y_inc_test,
        "x_eval_test": x_pre_test + x_inc_test,
        "y_eval_test": y_pre_test + y_inc_test,
    }

