"""Silent-weight erasure under Adam with coupled L2.

Adam with coupled L2 (torch.optim.Adam(weight_decay=lam)) feeds g + lam*w into Adam's normalised
update. For an element whose task gradient is small compared with the decay term (|g| < lam*|w|,
"silent"), the normalised update is dominated by lam*w and the element moves towards 0 by about lr
per step, whatever lam is. AdamW instead shrinks every element by a factor (1 - lr*lam) per step.

`DecayAdam` reproduces torch's coupled Adam exactly (mode 'coupled') and adds two controls:
  'masked'       coupled decay only where the element is NOT silent (|g| >= c*lam*|w|)
  'silent_only'  coupled decay only where the element IS silent
  'none'         no decay (plain Adam); silence is still measured against `lam_ref`
Every mode records, from the raw task gradient (before any decay is added):
  per-element running sum of g^2 (for per-unit silence over the whole phase), and
  the per-epoch fraction of silent elements.
`StatsAdamW` is torch AdamW plus the same recording.
"""
from collections import OrderedDict

import torch
import torch.nn as nn


class _GradRecorder:
    def _init_rec(self, lam_ref, c):
        self.lam_ref, self.c = float(lam_ref), float(c)
        self.g2 = {}
        self.n_steps = 0
        self._sil = self._tot = 0

    @torch.no_grad()
    def _record(self):
        """Accumulate raw g^2 and count silent elements; returns per-param silent masks."""
        masks = {}
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                acc = self.g2.get(p)
                if acc is None:
                    self.g2[p] = g.detach().float().pow(2).clone()
                else:
                    acc.add_(g.detach().float().pow(2))
                if self.lam_ref > 0:
                    m = g.abs() < self.c * self.lam_ref * p.abs()
                    masks[p] = m
                    self._sil += int(m.sum())
                    self._tot += m.numel()
        self.n_steps += 1
        return masks

    def pop_silent_fraction(self):
        f = self._sil / self._tot if self._tot else None
        self._sil = self._tot = 0
        return f


class DecayAdam(torch.optim.Adam, _GradRecorder):
    MODES = ("coupled", "masked", "silent_only", "none")

    def __init__(self, params, lr, lam, mode="coupled", c=1.0, lam_ref=None):
        if mode not in self.MODES:
            raise ValueError(mode)
        super().__init__(params, lr=lr, weight_decay=0.0)
        self.lam, self.mode = float(lam), mode
        self._init_rec(lam if lam_ref is None else lam_ref, c)

    @torch.no_grad()
    def step(self, closure=None):
        masks = self._record()
        if self.mode != "none" and self.lam > 0:
            for grp in self.param_groups:
                for p in grp["params"]:
                    if p.grad is None:
                        continue
                    d = p.detach() * self.lam
                    if self.mode == "coupled":
                        p.grad.add_(d)
                    else:
                        m = masks.get(p)
                        if m is None:  # lam_ref differs from lam: recompute the mask for this lam
                            m = p.grad.abs() < self.c * self.lam * p.abs()
                        p.grad.add_(d * (m if self.mode == "silent_only" else ~m))
        return super().step(closure)


class StatsAdamW(torch.optim.AdamW, _GradRecorder):
    def __init__(self, params, lr, lam, c=1.0):
        super().__init__(params, lr=lr, weight_decay=lam)
        self._init_rec(lam, c)

    @torch.no_grad()
    def step(self, closure=None):
        self._record()
        return super().step(closure)


def make_variant(name, groups, lr, lam, lam_ref=None, c=1.0):
    """name: adam (no decay) | adam_l2 | adam_l2_masked | adam_l2_silent_only | adamw."""
    if name == "adamw":
        return StatsAdamW(groups, lr, lam, c=c)
    mode = {"adam": "none", "adam_l2": "coupled", "adam_l2_masked": "masked",
            "adam_l2_silent_only": "silent_only"}[name]
    return DecayAdam(groups, lr, lam, mode=mode, c=c, lam_ref=lam_ref)


# --------------------------------------------------------------------------- per-unit bookkeeping
_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)


def backbone_params(model):
    """(name, param, kind, layer tag) for every trainable backbone parameter.
    kind: 'weight' (conv/linear, units = output rows), 'norm_scale' (BN/LN gamma), 'norm_shift' (beta),
    'bias' (other 1-d). The classifier is excluded."""
    mod_of = {}
    for mn, m in model.named_modules():
        for pn, _ in m.named_parameters(recurse=False):
            mod_of[f"{mn}.{pn}" if mn else pn] = m
    out = []
    for n, p in model.named_parameters():
        tag = model.layer_of(n)
        if tag is None or tag == "classifier" or not p.requires_grad:
            continue
        m = mod_of.get(n)
        if isinstance(m, _NORM_TYPES):
            kind = "norm_scale" if n.endswith("weight") else "norm_shift"
        elif p.dim() > 1:
            kind = "weight"
        else:
            kind = "bias"
        out.append((n, p, kind, tag))
    return out


def unit_values(t):
    """Per-unit magnitude: row L2 norm for >=2-d tensors, |x| for 1-d."""
    t = t.detach().float()
    return t.flatten(1).norm(dim=1) if t.dim() > 1 else t.abs()


def unit_rms(t):
    t = t.detach().float()
    return t.flatten(1).pow(2).mean(1).sqrt() if t.dim() > 1 else t.abs()


def fisher_diag(model, loader, head_slice, n_batches=20):
    """Per-element mean squared gradient of the head_slice loss (eval-mode BN; buffers untouched)."""
    import torch.nn.functional as F
    was = model.training
    model.eval()
    acc = OrderedDict((n, torch.zeros_like(p, dtype=torch.float32)) for n, p in model.named_parameters())
    k = 0
    for x, y in loader:
        model.zero_grad(set_to_none=True)
        logits = model(x)[:, head_slice[0]:head_slice[1]]
        F.cross_entropy(logits.float(), y).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                acc[n].add_(p.grad.detach().float().pow(2))
        k += 1
        if k >= n_batches:
            break
    model.zero_grad(set_to_none=True)
    model.train(was)
    return {n: a / max(k, 1) for n, a in acc.items()}
