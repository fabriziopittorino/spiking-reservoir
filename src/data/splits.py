import numpy as np


def split_indices(indices, val_fraction, seed):
    idx = np.array(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = int(len(idx) * val_fraction)
    return idx[n_val:].tolist(), idx[:n_val].tolist()


def validate_class_incremental_splits(y_train, y_test, removed_class, splits):
    pretrain_train = set(splits["pretrain_train"])
    pretrain_val = set(splits["pretrain_val"])
    removed_train = set(splits["removed_train"])
    removed_val = set(splits["removed_val"])
    pretrain_test = set(splits["pretrain_test"])
    removed_test = set(splits["removed_test"])

    def _assert_disjoint(a, b, a_name, b_name):
        overlap = a.intersection(b)
        if overlap:
            sample = sorted(list(overlap))[:10]
            raise ValueError(
                f"Split integrity error: {a_name} and {b_name} overlap. "
                f"overlap_count={len(overlap)}, example_indices={sample}"
            )

    _assert_disjoint(pretrain_train, pretrain_val, "pretrain_train", "pretrain_val")
    _assert_disjoint(removed_train, removed_val, "removed_train", "removed_val")
    _assert_disjoint(pretrain_train, removed_train, "pretrain_train", "removed_train")
    _assert_disjoint(pretrain_train, removed_val, "pretrain_train", "removed_val")
    _assert_disjoint(pretrain_val, removed_train, "pretrain_val", "removed_train")
    _assert_disjoint(pretrain_val, removed_val, "pretrain_val", "removed_val")
    _assert_disjoint(pretrain_test, removed_test, "pretrain_test", "removed_test")

    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)
    bad_pretrain_train = [i for i in pretrain_train if int(y_train[i]) == int(removed_class)]
    bad_pretrain_val = [i for i in pretrain_val if int(y_train[i]) == int(removed_class)]
    bad_pretrain_test = [i for i in pretrain_test if int(y_test[i]) == int(removed_class)]
    if bad_pretrain_train or bad_pretrain_val or bad_pretrain_test:
        raise ValueError(
            "Split integrity error: removed_class appears in pretrain splits. "
            f"removed_class={removed_class}, "
            f"pretrain_train_hits={len(bad_pretrain_train)}, "
            f"pretrain_val_hits={len(bad_pretrain_val)}, "
            f"pretrain_test_hits={len(bad_pretrain_test)}"
        )

    bad_removed_train = [i for i in removed_train if int(y_train[i]) != int(removed_class)]
    bad_removed_val = [i for i in removed_val if int(y_train[i]) != int(removed_class)]
    bad_removed_test = [i for i in removed_test if int(y_test[i]) != int(removed_class)]
    if bad_removed_train or bad_removed_val or bad_removed_test:
        raise ValueError(
            "Split integrity error: non-removed classes appear in removed_class splits. "
            f"removed_class={removed_class}, "
            f"removed_train_mismatches={len(bad_removed_train)}, "
            f"removed_val_mismatches={len(bad_removed_val)}, "
            f"removed_test_mismatches={len(bad_removed_test)}"
        )


def build_class_incremental_splits(y_train, y_test, removed_class, seed=42, pretrain_val_fraction=0.1, removed_val_fraction=0.2):
    pretrain_train_pool = np.where(y_train != removed_class)[0].tolist()
    removed_train_pool = np.where(y_train == removed_class)[0].tolist()
    pretrain_test_pool = np.where(y_test != removed_class)[0].tolist()
    removed_test_pool = np.where(y_test == removed_class)[0].tolist()
    pretrain_train, pretrain_val = split_indices(pretrain_train_pool, pretrain_val_fraction, seed)
    removed_train, removed_val = split_indices(removed_train_pool, removed_val_fraction, seed)
    return {
        "pretrain_train": pretrain_train,
        "pretrain_val": pretrain_val,
        "pretrain_test": pretrain_test_pool,
        "removed_train": removed_train,
        "removed_val": removed_val,
        "removed_test": removed_test_pool,
    }
    validate_class_incremental_splits(y_train, y_test, removed_class, splits)
    return splits

