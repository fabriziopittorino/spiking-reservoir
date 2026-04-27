from pathlib import Path
import json


class ExperimentLogger:
    def __init__(self, cfg, out_dir):
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tb = None
        self.wandb = None
        self._step = 0

        if cfg["logging"].get("tensorboard", {}).get("enabled", True):
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(log_dir=str(self.out_dir / "tensorboard"))
            except Exception:
                self.tb = None

        if cfg["logging"].get("wandb", {}).get("enabled", False):
            try:
                import wandb
                self.wandb = wandb.init(
                    project=cfg["logging"]["wandb"].get("project", cfg["logging"].get("wandb_project", "class_incremental_naive")),
                    mode=cfg["logging"]["wandb"].get("mode", "offline"),
                    config=cfg,
                )
            except Exception:
                self.wandb = None

    def log_scalars(self, metrics: dict, step=None, prefix=""):
        s = self._step if step is None else step
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                tag = f"{prefix}{k}" if prefix else k
                if self.tb is not None:
                    self.tb.add_scalar(tag, float(v), s)
        if self.wandb is not None:
            self.wandb.log({(f"{prefix}{k}" if prefix else k): v for k, v in metrics.items() if isinstance(v, (int, float))}, step=s)
        self._step = max(self._step, s + 1)

    def log_table_json(self, name, obj):
        path = self.out_dir / f"{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    def close(self):
        if self.tb is not None:
            self.tb.flush()
            self.tb.close()
        if self.wandb is not None:
            self.wandb.finish()

