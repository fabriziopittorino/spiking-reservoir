# Reservoir_CL HOW_TO

This guide explains how to run and monitor the full SHD class-incremental workflow.

It covers:

- preflight checks,
- pretrain and incremental commands,
- TensorBoard setup and usage,
- Weights & Biases (local/offline and online),
- what is still needed to reach paper-grade ML experimentation standards.

---

## 1) Basic run sequence

Recommended order:

1. Run preflight check.
2. Run short smoke pretrain/incremental.
3. Run full pretrain.
4. Run full incremental.
5. Visualize and export results.

---

## 2) Command quickstart

Run commands from project root:

`Continual Learning/Reservoir_CL`

## 2.1 Preflight

```bash
python experiments/run_preflight_check.py \
  --config configs/naive_icl.yaml \
  --output outputs/preflight \
  --pretrained outputs/pretrain_only/checkpoints/best_pretrain.pt
```

Expected:

- `outputs/preflight/preflight_report.json`
- PASS/FAIL lines in terminal

## 2.2 Pretrain (19 classes, one excluded)

```bash
python experiments/run_pretrain.py \
  --config configs/pretrain19.yaml \
  --output outputs/pretrain_only
```

Expected key outputs:

- `outputs/pretrain_only/checkpoints/best_pretrain.pt`
- `outputs/pretrain_only/results.json`
- `outputs/pretrain_only/provenance.json`
- `outputs/pretrain_only/sample_accounting.json`

## 2.3 Incremental (excluded class)

```bash
python experiments/run_incremental.py \
  --config configs/naive_icl.yaml \
  --output outputs/incremental_only \
  --pretrained outputs/pretrain_only/checkpoints/best_pretrain.pt
```

Expected key outputs:

- `outputs/incremental_only/checkpoints/best_incremental.pt`
- `outputs/incremental_only/results.json`
- `outputs/incremental_only/provenance.json`
- `outputs/incremental_only/sample_accounting.json`

---

## 3) Smoke-test mode (cheap validation)

Before long runs, do a 1-2 epoch check.

## 3.1 Create temporary configs

Copy configs and reduce:

- `training.epochs_pretrain: 1` or `2`
- `training.epochs_increment: 1` or `2`

Do not change class/split settings during smoke tests.

## 3.2 Run smoke commands

Use the same commands as above but with temporary smoke configs.

Accept smoke run only if:

- no crashes,
- all expected artifacts exist,
- `sample_accounting` reports `dropped_samples: 0`,
- full eval history contains per-class metrics.

---

## 4) TensorBoard setup and usage

## 4.1 Install

```bash
pip install tensorboard
```

## 4.2 Start TensorBoard

```bash
tensorboard --logdir outputs --port 6006
```

Open:

[http://localhost:6006](http://localhost:6006)

## 4.3 What to inspect

- Pretrain scalars (`pretrain/*`): loss, aggregate metrics.
- Incremental scalars (`incremental/*`): old/new/overall trends.
- Epoch JSON tables in run log dirs for richer diagnostics.

## 4.4 Common TensorBoard issues

- No charts: check `logging.tensorboard.enabled: true`.
- Empty run: verify the command wrote into the expected `--output` path.
- Port conflict: change `--port`.

---

## 5) Weights & Biases (W&B)

## 5.1 Offline/local mode

Set in config:

```yaml
logging:
  wandb:
    enabled: true
    mode: offline
```

This logs locally without internet sync.

## 5.2 Online mode

1. Install and login:

```bash
pip install wandb
wandb login
```

2. Set config:

```yaml
logging:
  wandb:
    enabled: true
    mode: online
```

3. Optionally set project name:

```yaml
logging:
  wandb_project: your_project_name
```

## 5.3 Sync offline runs later

```bash
wandb sync path/to/offline-run-dir
```

## 5.4 W&B checks

- Ensure config snapshots are attached.
- Track pretrain and incremental runs with clear run names/tags.
- Log seed and major hyperparameters for reproducibility.

---

## 6) PASS/FAIL validation checklist per run

After each run, verify:

- `results.json` exists and is valid JSON.
- `provenance.json` exists.
- `sample_accounting.json` exists.
- `class_order` and `removed_class` are explicit at top-level results.
- `full_eval_history` exists and contains per-class metrics.
- best checkpoint file exists.

If any check fails, mark run invalid and do not include it in final comparisons.

---

## 7) Suggested experiment logging template

For every run record:

- date/time
- git commit hash
- config file path and diffs from baseline
- random seed(s)
- command used
- output directory
- key metrics (overall, macro, balanced, old/new, per-class summary)
- notes on anomalies/failures

---

## 8) What is still missing for paper-grade ML experiments

The current setup is good for robust internal experiments, but to be on par with strong research practice, add:

## 8.1 Hydra + structured YAML configuration

Why:

- cleaner config composition,
- reproducible override tracking,
- easier sweep orchestration.

How (step-by-step):

1. Add Hydra/OmegaConf dependencies.
2. Move configs into grouped structure (`dataset/`, `model/`, `training/`, `logging/`).
3. Replace ad-hoc argument parsing with Hydra main entrypoints.
4. Ensure each run auto-saves resolved config and overrides.

## 8.2 Dockerized environment

Why:

- deterministic runtime environment across machines.

How:

1. Build Dockerfile with pinned Python/CUDA/PyTorch versions.
2. Add a small entrypoint script for preflight/pretrain/incremental.
3. Mount data and outputs explicitly.
4. Validate same config gives same artifacts inside/outside container.

## 8.3 Ray Tune / systematic HPO

Why:

- avoids manual cherry-picking and underexplored hyperparameter space.

How:

1. Define search spaces for key SNN params.
2. Add scheduler (ASHA/MedianStopping).
3. Log trial configs and outcomes to a central store.
4. Re-run best trials on multiple seeds.

## 8.4 Multi-seed statistics and uncertainty reporting

Why:

- single-seed claims are weak and unstable.

How:

1. Run each setting on multiple seeds (for example 3-10).
2. Report mean, std, and confidence intervals.
3. Include per-class variability.

## 8.5 Automated CI checks

Why:

- catches regressions before expensive runs.

How:

1. Add preflight check in CI.
2. Add tiny smoke training job in CI.
3. Fail CI if required artifacts/fields are missing.

---

## 9) Minimal "ready to launch" criteria

You are ready for expensive runs when:

- preflight PASS,
- smoke runs PASS,
- checkpoint compatibility is validated,
- output artifacts are complete and parseable,
- monitoring (TensorBoard and optional W&B) is operational.

At that point, scale to full epochs and begin comparative experiments.
