"""Minimal LoRA for any PyTorch model (Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022).

apply_lora(model, r, alpha)  freezes the model and adds a trainable low-rank update W + (alpha/r)*B@A to
    every nn.Linear, every 1x1 Conv1d/Conv2d (point-wise convolutions = linear maps over channels) and the packed
    in_proj_weight of nn.MultiheadAttention. Uses torch parametrizations, so the forward code is unchanged.
merged_state_dict(model)  returns a state_dict with the updates merged into the plain weights (same keys as the
    original model), so the inference code needs no LoRA at all.
"""
import torch
from torch import nn
from torch.nn.utils import parametrize


class LoRADelta(nn.Module):
    def __init__(self, shape, r, alpha, device=None):
        super().__init__()
        out_f, in_f = shape[0], int(torch.tensor(shape[1:]).prod())
        self.A = nn.Parameter(torch.randn(r, in_f, device=device) / r)
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device))       # zero init: training starts exactly at the base model
        self.scale = alpha / r
        self.shape = tuple(shape)

    def forward(self, W):
        return W + (self.scale * (self.B @ self.A)).view(self.shape)


def _targets(model):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            yield name, mod, "weight"
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d)) and all(k == 1 for k in mod.kernel_size) and mod.groups == 1:
            yield name, mod, "weight"
        elif isinstance(mod, nn.MultiheadAttention) and mod.in_proj_weight is not None:
            yield name, mod, "in_proj_weight"


def apply_lora(model, r=8, alpha=16, train_norms=False):
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod, pname in list(_targets(model)):
        W = getattr(mod, pname)
        parametrize.register_parametrization(mod, pname, LoRADelta(W.shape, r, alpha, W.device))
        n += 1
    for name, p in model.named_parameters():
        if ".parametrizations." in name and (name.endswith(".A") or name.endswith(".B")):
            p.requires_grad_(True)
        elif train_norms and (name.endswith(".bias") or "slope" in name):
            p.requires_grad_(True)
    if train_norms:       # normalisation layers found by type (index-named InstanceNorm/LayerNorm/GroupNorm too)
        norm_types = (nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm)
        for mod in model.modules():
            if isinstance(mod, norm_types):
                for p in mod.parameters(recurse=False):
                    p.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for n_, p in model.named_parameters() if not n_.endswith((".A", ".B")))
    return n, trainable, total


def merged_state_dict(model):
    """Plain-model state_dict with W + delta merged. Built directly (no deepcopy + remove_parametrizations: the
    parametrized class is shared between copies, so removing it from a copy would also strip the original)."""
    sd = {k: v for k, v in model.state_dict().items() if ".parametrizations." not in k}
    for name, mod in model.named_modules():
        if parametrize.is_parametrized(mod):
            for pname in mod.parametrizations.keys():
                sd[f"{name}.{pname}" if name else pname] = getattr(mod, pname).detach().clone()
    return sd
