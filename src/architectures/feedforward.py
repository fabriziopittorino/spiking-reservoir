import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class FeedforwardSNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model = cfg["model"]
        syn = model.get("synaptic", {})
        h1, h2, h3 = model["hidden_sizes"]
        nin = model["input_size"]
        nout = model["output_size_total"]
        slope = float(model.get("surrogate_slope", 100.0))
        spg = surrogate.fast_sigmoid(slope=slope)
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
        self.fc1 = nn.Linear(nin, h1, bias=False)
        self.fc2 = nn.Linear(h1, h2, bias=False)
        self.fc3 = nn.Linear(h2, h3, bias=False)
        self.out = nn.Linear(h3, nout, bias=False)
        self.l1 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spg,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )
        self.l2 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spg,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )
        self.l3 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spg,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )

    def forward(self, x, return_states=False):
        b, t, _ = x.shape
        h1 = self.fc1.out_features; h2 = self.fc2.out_features; h3 = self.fc3.out_features
        syn1 = x.new_zeros((b, h1)); mem1 = x.new_zeros((b, h1)); spk1 = x.new_zeros((b, h1))
        syn2 = x.new_zeros((b, h2)); mem2 = x.new_zeros((b, h2)); spk2 = x.new_zeros((b, h2))
        syn3 = x.new_zeros((b, h3)); mem3 = x.new_zeros((b, h3)); spk3 = x.new_zeros((b, h3))
        spk_hist, mem_hist, syn_hist = [], [], []
        for i in range(t):
            spk1, syn1, mem1 = self.l1(self.fc1(x[:, i]), syn1, mem1)
            spk2, syn2, mem2 = self.l2(self.fc2(spk1), syn2, mem2)
            spk3, syn3, mem3 = self.l3(self.fc3(spk2), syn3, mem3)
            spk_hist.append(spk3); mem_hist.append(mem3); syn_hist.append(syn3)
        spk_hist = torch.stack(spk_hist, 1)
        logits = self.out(spk_hist)
        out = torch.cumsum(logits, dim=1)
        out = torch.cat([out[:, :1] * 0.0, out], dim=1)
        if return_states:
            return out, {"mem_rec": torch.stack(mem_hist, 1), "spk_rec": spk_hist, "syn_rec": torch.stack(syn_hist, 1)}
        return out, None

