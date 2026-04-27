from pathlib import Path
import json

try:
    import yaml
except Exception:
    yaml = None


def load_config(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if yaml is None:
        raise ImportError("PyYAML is required to load config.")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def dump_resolved_config(cfg, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "resolved_config.json"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    if yaml is not None:
        ypath = out_dir / "resolved_config.yaml"
        with open(ypath, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    return jpath

