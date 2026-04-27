import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class RecurrentSNN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        model = cfg["model"]
        syn = model.get("synaptic", {})
        h1, h2, h3 = model["hidden_sizes"]
        nin = model["input_size"]
        nout = model["output_size_total"]
        slope = float(model.get("surrogate_slope", 100.0))
        spike_grad = surrogate.fast_sigmoid(slope=slope)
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

        self.w1 = nn.Parameter(torch.empty(nin, h1))
        self.w2 = nn.Parameter(torch.empty(h1, h2))
        self.w3 = nn.Parameter(torch.empty(h2, h3))
        self.v1 = nn.Parameter(torch.empty(h1, h1))
        self.v2 = nn.Parameter(torch.empty(h2, h2))
        self.v3 = nn.Parameter(torch.empty(h3, h3))
        self.w_out = nn.Parameter(torch.empty(h3, nout))

        ws = float(model["weight_scale"])
        for p, fan in [(self.w1, nin), (self.w2, h1), (self.w3, h2), (self.v1, h1), (self.v2, h2), (self.v3, h3), (self.w_out, h3)]:
            nn.init.normal_(p, mean=0.0, std=ws / fan**0.5)

        self.lif1 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spike_grad,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )
        self.lif2 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spike_grad,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )
        self.lif3 = snn.Synaptic(
            alpha=alpha, beta=beta, threshold=threshold, spike_grad=spike_grad,
            surrogate_disable=surrogate_disable, init_hidden=init_hidden, inhibition=inhibition,
            learn_alpha=learn_alpha, learn_beta=learn_beta, learn_threshold=learn_threshold,
            reset_mechanism=reset_mech, state_quant=False, output=False, reset_delay=reset_delay,
        )

    def forward(self, x, return_states=False):
        b, t, _ = x.shape
        h1 = self.w1.shape[1]
        h2 = self.w2.shape[1]
        h3 = self.w3.shape[1]
        syn1 = x.new_zeros((b, h1)); mem1 = x.new_zeros((b, h1)); spk1 = x.new_zeros((b, h1))
        syn2 = x.new_zeros((b, h2)); mem2 = x.new_zeros((b, h2)); spk2 = x.new_zeros((b, h2))
        syn3 = x.new_zeros((b, h3)); mem3 = x.new_zeros((b, h3)); spk3 = x.new_zeros((b, h3))
        mem_rec, spk_rec, syn_rec = [], [], []
        h1_in = torch.einsum("abc,cd->abd", x, self.w1)
        for i in range(t):
            cur1 = h1_in[:, i] + torch.einsum("ab,bc->ac", spk1, self.v1)
            spk1, syn1, mem1 = self.lif1(cur1, syn1, mem1)
            cur2 = torch.einsum("ab,bc->ac", spk1, self.w2) + torch.einsum("ab,bc->ac", spk2, self.v2)
            spk2, syn2, mem2 = self.lif2(cur2, syn2, mem2)
            cur3 = torch.einsum("ab,bc->ac", spk2, self.w3) + torch.einsum("ab,bc->ac", spk3, self.v3)
            spk3, syn3, mem3 = self.lif3(cur3, syn3, mem3)
            mem_rec.append(mem3); spk_rec.append(spk3); syn_rec.append(syn3)
        spk_hist = torch.stack(spk_rec, dim=1)
        h4 = torch.einsum("abc,cd->abd", spk_hist, self.w_out)
        flt = x.new_zeros((b, self.w_out.shape[1]))
        out = x.new_zeros((b, self.w_out.shape[1]))
        out_rec = [out]
        for i in range(t):
            flt = self.lif1.alpha * flt + h4[:, i]
            out = self.lif1.beta * out + flt
            out_rec.append(out)
        out_rec = torch.stack(out_rec, dim=1)
        if return_states:
            return out_rec, {"mem_rec": torch.stack(mem_rec, dim=1), "spk_rec": spk_hist, "syn_rec": torch.stack(syn_rec, dim=1)}
        return out_rec, None

