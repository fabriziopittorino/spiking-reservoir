# Reservoir_CL End-to-End Execution Plan

This document is the execution checklist for a full class-incremental SHD experiment:

1. Pretrain on 19 classes (exclude one removed class).
2. Incrementally train/evaluate on the excluded class.
3. Produce auditable artifacts, diagnostics, and visualizations.
4. Reach a research-grade setup standard.

If every item below is completed and passes, the setup is considered reliable for serious experiments.

---

## 0) Scope and success criteria

### Mandatory success criteria

- [ ] Pretraining uses only old classes (removed class excluded everywhere in pretrain pools).
- [ ] Incremental phase loads the intended pretrained checkpoint and passes compatibility checks.
- [ ] No hidden sample drops (`dropped_samples == 0` in accounting reports).
- [ ] Final outputs include aggregate and per-class metrics.
- [ ] Full provenance is saved (config, dataset hash, checkpoint path, class metadata).

### Experiment outputs that must exist

- [ ] `outputs/pretrain_only/results.json`
- [ ] `outputs/pretrain_only/sample_accounting.json`
- [ ] `outputs/pretrain_only/provenance.json`
- [ ] `outputs/pretrain_only/checkpoints/best_pretrain.pt`
- [ ] `outputs/incremental_only/results.json`
- [ ] `outputs/incremental_only/sample_accounting.json`
- [ ] `outputs/incremental_only/provenance.json`
- [ ] `outputs/incremental_only/checkpoints/best_incremental.pt`
- [ ] `outputs/preflight/preflight_report.json`

---

## 1) Environment readiness

### 1.1 Python and dependencies

- [ ] Use a dedicated virtual environment (conda/venv).
- [ ] Install all required Python dependencies (including `torch`, `snntorch`, `h5py`, `numpy`, `matplotlib`, `tensorboard`, `wandb`).
- [ ] Confirm CUDA/GPU availability if applicable.

### 1.2 Path and data setup

- [ ] Verify dataset paths in:
  - `configs/pretrain19.yaml`
  - `configs/naive_icl.yaml`
- [ ] Confirm `dataset.data_root` + `dataset.cache_subdir` are writable and consistent.
- [ ] Confirm SHD files are available (`shd_train.h5`, `shd_test.h5`) after downloader runs.

---

## 2) Static preflight checks (no training)

Run preflight first; this is the gate before any expensive run.

### 2.1 Execute smoke preflight

- [ ] Run `experiments/run_preflight_check.py` with incremental config.
- [ ] Confirm preflight prints PASS for split checks.
- [ ] Confirm checkpoint check is PASS (or SKIP only if intentionally not validating checkpoint yet).

### 2.2 Inspect preflight report

- [ ] Open `outputs/preflight/preflight_report.json`.
- [ ] Confirm:
  - `split_check.pass == true`
  - `checkpoint_check.pass == true` (when pretrained checkpoint provided)
  - `sample_accounting.batch_accounting.*.dropped_samples == 0`

### 2.3 Failure handling rules

- [ ] If split check fails: stop and fix split logic/config mismatch first.
- [ ] If checkpoint check fails: stop and fix path/class metadata/model compatibility first.
- [ ] If dropped samples are non-zero: stop and inspect batching code path before proceeding.

---

## 3) Short smoke training trials (few epochs)

Purpose: verify pipeline functionality cheaply before full compute spend.

### 3.1 Create temporary smoke configs

- [ ] Copy configs and reduce:
  - `training.epochs_pretrain` to `1-2`
  - `training.epochs_increment` to `1-2`
  - keep all split/class settings unchanged
- [ ] Save as temporary files (for example under `configs/tmp/`).

### 3.2 Smoke pretrain

- [ ] Run `run_pretrain.py` with smoke pretrain config.
- [ ] Verify outputs are created and `results.json` includes:
  - `class_order`
  - `removed_class`
  - `old_classes`
  - `full_eval_history`
- [ ] Check `sample_accounting.json` for zero dropped samples.

### 3.3 Smoke incremental

- [ ] Run `run_incremental.py` with smoke incremental config and explicit pretrained checkpoint.
- [ ] Verify checkpoint path resolution/compatibility passes.
- [ ] Verify `results.json` includes:
  - `class_order`
  - `removed_class`
  - `old_classes`
  - `seen_classes`
  - `loaded_pretrained_checkpoint`
  - `full_eval_history`

### 3.4 Smoke acceptance gate

- [ ] No runtime crashes in either stage.
- [ ] Artifacts exist and are parseable JSON/PT.
- [ ] Metric values are finite (no NaN/Inf).
- [ ] Per-class metrics appear inside full eval history.

---

## 4) Full pretraining run (19 classes)

### 4.1 Pre-run checks

- [ ] Confirm `continual.removed_class` and `continual.class_order` are exactly intended.
- [ ] Confirm pretrain epochs and optimizer settings are final.
- [ ] Confirm output directory is clean or versioned to avoid artifact mixing.

### 4.2 Execute full pretrain

- [ ] Run pretraining with `configs/pretrain19.yaml` (or finalized equivalent).
- [ ] Track logs in TensorBoard and optional W&B.

### 4.3 Post-run validation

- [ ] Confirm best checkpoint exists and is usable.
- [ ] Confirm `results.json`, `provenance.json`, `sample_accounting.json` exist.
- [ ] Confirm old-class-only evaluation behavior is consistent with protocol.

---

## 5) Full incremental run (excluded class)

### 5.1 Pre-run checks

- [ ] Confirm incremental config points to intended pretrained checkpoint.
- [ ] Confirm checkpoint compatibility pass before full run.
- [ ] Confirm class metadata in config matches pretrain run (`class_order`, `removed_class`).

### 5.2 Execute full incremental

- [ ] Run `run_incremental.py` with finalized config and pretrained path.
- [ ] Monitor aggregate and class-wise behavior during training.

### 5.3 Post-run validation

- [ ] Confirm best incremental checkpoint exists.
- [ ] Confirm all JSON artifacts exist and include full eval history.
- [ ] Confirm aggregate + per-class metrics are present and coherent.

---

## 6) Visualization and diagnostics checklist

### 6.1 Core plots/tables

- [ ] Learning curves: train loss, seen accuracy, macro/balanced accuracy.
- [ ] Confusion matrix snapshots (at least final).
- [ ] Per-class accuracy table over time.

### 6.2 CL-specific diagnostics

- [ ] Compare old-class vs new-class accuracy.
- [ ] Verify no severe collapse of old classes after incremental phase.
- [ ] Track confidence/entropy trends for calibration sanity.

### 6.3 Reporting package

- [ ] Create a final experiment summary document (run config, key metrics, figures, failure notes).
- [ ] Attach provenance and dataset/checkpoint identifiers.

---

## 7) Reproducibility hardening checklist

- [ ] Fix random seeds and document them.
- [ ] Record package versions (`pip freeze` or conda env export).
- [ ] Ensure command lines used for each run are captured.
- [ ] Keep outputs isolated per run ID/timestamp.
- [ ] Avoid manual edits to produced artifacts.

---

## 8) Research-grade maturity roadmap

Use this section to move from a working pipeline to paper-grade rigor.

### Phase A: Config and experiment management

- [ ] Integrate Hydra/OmegaConf structured configs.
- [ ] Separate base config from overrides (dataset/model/training/logging).
- [ ] Add automatic run directory naming and config snapshotting.

### Phase B: Containerization and portability

- [ ] Create Dockerfile with pinned CUDA + Python + dependency versions.
- [ ] Add reproducible entrypoint scripts for preflight/pretrain/incremental.
- [ ] Validate same run behavior across machines.

### Phase C: Hyperparameter optimization

- [ ] Introduce Ray Tune for controlled sweeps.
- [ ] Define search spaces for SNN-sensitive params (lr, weight scale, tau, surrogate slope, regularization).
- [ ] Store sweep metadata and best-trial lineage.

### Phase D: Statistical rigor

- [ ] Run multiple seeds for each setting.
- [ ] Report mean/std and confidence intervals.
- [ ] Add ablation matrix (architecture choice, split seed, checkpoint strategy).

### Phase E: CI and quality gates

- [ ] Add automated preflight test in CI.
- [ ] Add lightweight smoke run test in CI (tiny epochs).
- [ ] Fail CI on missing required artifacts or metadata fields.

---

## 9) Final release gate (must be all true)

- [ ] Preflight PASS.
- [ ] Smoke trials PASS.
- [ ] Full pretrain PASS.
- [ ] Full incremental PASS.
- [ ] Visualization/report package complete.
- [ ] Reproducibility checklist complete.
- [ ] Research-grade roadmap Phase A/B at minimum started.

When all boxes are checked, the setup is considered robust enough for production-scale experimentation and publication-oriented iteration.
