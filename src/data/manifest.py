import hashlib
import numpy as np
import h5py


def dataset_manifest(train_path, test_path):
    h = hashlib.sha256()
    payload = {"train_path": str(train_path), "test_path": str(test_path)}
    for p in [train_path, test_path]:
        with h5py.File(p, "r") as f:
            y = np.array(f["labels"], dtype=np.int64)
            h.update(y.tobytes())
            payload[f"{p}_n"] = int(len(y))
    payload["dataset_manifest_hash"] = h.hexdigest()
    return payload

