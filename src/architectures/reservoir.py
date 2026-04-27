import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class ReservoirSNN(nn.Module):
    """Frozen recurrent reservoir + trainable readout."""

    def __init__(self, cfg):
        super().__init__()
        model = cfg["model"]
        syn = model.get("synaptic", {})
        nin = model["input_size"]
        h = model["hidden_sizes"][0]
        nout = model["output_size_total"]
        slope = float(model.get("surrogate_slope", 100.0))
        alpha_raw = syn.get("alpha")
        beta_raw = syn.get("beta")
        alpha = float(alpha_raw) if alpha_raw is not None else float(torch.exp(torch.tensor(-model["time_step"] / model["tau_syn"])).item())
        beta = float(beta_raw) if beta_raw is not None else float(torch.exp(torch.tensor(-model["time_step"] / model["tau_mem"])).item())
        threshold = float(syn.get("threshold", 1.0))
        reset_mech = str(syn.get("reset_mechanism", "zero"))
        learn_alpha = bool(syn.get("learn_alpha", False))
        learn_beta = bool(syn.get("learn_beta", False))
        learn_threshold = bool(syn.get("learn_threshold", False))
        surrogate_disable = bool(syn.get("surrogate_disable", False))
        init_hidden = bool(syn.get("init_hidden", False))
        inhibition = bool(syn.get("inhibition", False))
        reset_delay = bool(syn.get("reset_delay", True))
        spg = surrogate.fast_sigmoid(slope=slope)
        self.in_proj = nn.Linear(nin, h, bias=False)
        self.w_res = nn.Parameter(torch.empty(h, h), requires_grad=False)
        nn.init.normal_(self.w_res, mean=0.0, std=float(model["weight_scale"]) / h**0.5)
        self.readout = nn.Linear(h, nout, bias=False)
        self.lif = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spg,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )

    def forward(self, x, return_states=False):
        b, t, _ = x.shape
        h = self.readout.in_features
        syn = x.new_zeros((b, h)); mem = x.new_zeros((b, h)); spk = x.new_zeros((b, h))
        spk_hist, mem_hist, syn_hist = [], [], []
        for i in range(t):
            cur = self.in_proj(x[:, i]) + torch.einsum("ab,bc->ac", spk, self.w_res)
            spk, syn, mem = self.lif(cur, syn, mem)
            spk_hist.append(spk); mem_hist.append(mem); syn_hist.append(syn)
        spk_hist = torch.stack(spk_hist, 1)
        out = torch.cat([x.new_zeros((b, 1, self.readout.out_features)), torch.cumsum(self.readout(spk_hist), dim=1)], dim=1)
        if return_states:
            return out, {"mem_rec": torch.stack(mem_hist, 1), "spk_rec": spk_hist, "syn_rec": torch.stack(syn_hist, 1)}
        return out, None

