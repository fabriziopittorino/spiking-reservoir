import json
import math
import os
import unittest
from pathlib import Path


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _assert_finite_numbers(value, breadcrumb="root"):
    if isinstance(value, bool):
        return
    if isinstance(value, (int,)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AssertionError(f"Non-finite float at {breadcrumb}: {value}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _assert_finite_numbers(item, f"{breadcrumb}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite_numbers(item, f"{breadcrumb}.{key}")


class TestOutputContracts(unittest.TestCase):
    def _require_env_dir(self, key: str):
        raw = os.environ.get(key)
        if not raw:
            self.skipTest(f"{key} is not set")
        path = Path(raw).resolve()
        self.assertTrue(path.exists(), f"{key} does not exist: {path}")
        return path

    def _assert_common_artifacts(self, out_dir: Path):
        for filename in ("results.json", "sample_accounting.json", "provenance.json"):
            self.assertTrue((out_dir / filename).exists(), f"Missing {filename} in {out_dir}")
        self.assertTrue((out_dir / "checkpoints").exists(), f"Missing checkpoints directory in {out_dir}")
        self.assertTrue((out_dir / "logs").exists(), f"Missing logs directory in {out_dir}")

    def _assert_accounting(self, accounting):
        batch_sections = accounting.get("batch_accounting", {})
        self.assertTrue(batch_sections, "Missing sample_accounting.batch_accounting")
        for name, section in batch_sections.items():
            dropped = int(section.get("dropped_samples", -1))
            self.assertEqual(dropped, 0, f"dropped_samples != 0 for {name}")

    def test_pretrain_outputs_contract(self):
        out_dir = self._require_env_dir("PRETRAIN_OUTPUT_DIR")
        self._assert_common_artifacts(out_dir)

        results = _load_json(out_dir / "results.json")
        accounting = _load_json(out_dir / "sample_accounting.json")
        _assert_finite_numbers(results)

        for key in ("class_order", "removed_class", "old_classes", "full_eval_history", "best_path", "last_path"):
            self.assertIn(key, results, f"Missing key in pretrain results: {key}")
        self.assertTrue(results["full_eval_history"], "Pretrain full_eval_history is empty")
        self._assert_accounting(accounting)

        self.assertTrue((out_dir / "checkpoints" / "best_pretrain.pt").exists(), "Missing best_pretrain.pt")
        self.assertTrue((out_dir / "checkpoints" / "last_pretrain.pt").exists(), "Missing last_pretrain.pt")

    def test_incremental_outputs_contract(self):
        out_dir = self._require_env_dir("INCREMENTAL_OUTPUT_DIR")
        self._assert_common_artifacts(out_dir)

        results = _load_json(out_dir / "results.json")
        accounting = _load_json(out_dir / "sample_accounting.json")
        _assert_finite_numbers(results)

        for key in (
            "class_order",
            "removed_class",
            "old_classes",
            "seen_classes",
            "loaded_pretrained_checkpoint",
            "full_eval_history",
            "best_path",
            "last_path",
        ):
            self.assertIn(key, results, f"Missing key in incremental results: {key}")
        self.assertTrue(results["full_eval_history"], "Incremental full_eval_history is empty")
        self._assert_accounting(accounting)

        self.assertTrue((out_dir / "checkpoints" / "best_incremental.pt").exists(), "Missing best_incremental.pt")
        self.assertTrue((out_dir / "checkpoints" / "last_incremental.pt").exists(), "Missing last_incremental.pt")


if __name__ == "__main__":
    unittest.main()
