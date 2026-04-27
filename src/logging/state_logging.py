from pathlib import Path
import json
import torch


def _silent_frac(spk, eps=1e-6):
    rate = spk.mean(dim=(0, 1))
    return float((rate <= eps).float().mean().item())


def _saturated_frac(spk, thr=0.9):
    rate = spk.mean(dim=(0, 1))
    return float((rate >= thr).float().mean().item())


def state_scalar_summaries(states: dict, threshold=1.0):
    mem = states.get("mem_rec")
    syn = states.get("syn_rec")
    spk = states.get("spk_rec")
    out = {}
    if spk is not None:
        out.update({
            "spike_rate_mean": float(spk.mean().item()),
            "spike_rate_std": float(spk.std().item()),
            "silent_neuron_fraction": _silent_frac(spk),
            "saturated_neuron_fraction": _saturated_frac(spk),
        })
    if mem is not None:
        out.update({
            "vmem_mean": float(mem.mean().item()),
            "vmem_std": float(mem.std().item()),
            "threshold_distance_mean": float((mem - threshold).mean().item()),
        })
    if syn is not None:
        out.update({
            "vsyn_mean": float(syn.mean().item()),
            "vsyn_std": float(syn.std().item()),
        })
    return out


def state_temporal_summaries(states: dict):
    out = {}
    for key in ("spk_rec", "mem_rec", "syn_rec"):
        t = states.get(key)
        if t is not None:
            out[f"{key}_mean_over_time"] = t.mean(dim=(0, 2)).detach().cpu().tolist()
    return out


def save_raw_traces(path, batch, states, logits, labels, phase, epoch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "phase": phase,
        "epoch": int(epoch),
        "input": batch.detach().cpu().tolist() if isinstance(batch, torch.Tensor) else None,
        "states": {k: (v.detach().cpu().tolist() if isinstance(v, torch.Tensor) else None) for k, v in states.items()},
        "logits": logits.detach().cpu().tolist(),
        "labels": labels.detach().cpu().tolist(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

