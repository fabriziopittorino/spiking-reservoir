import platform
import subprocess
from datetime import datetime
import torch


def _git_hash(repo_root):
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def gather_provenance(cfg, repo_root, dataset_manifest, checkpoint_path=None):
    return {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "git_commit_hash": _git_hash(repo_root),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": int(cfg["dataset"]["split_seed"]),
        "config": cfg,
        "dataset_manifest": dataset_manifest,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
    }

