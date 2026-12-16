"""Optimisers, the two-phase training loop, and per-epoch trackers."""
import time
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gdc import AcrossStepGDC, ActivationDiagnostics, PerSampleGDC
from .models import param_groups_by_layer
from .scores import linear_cka

DEFAULT_LR = {"sgd": 0.05, "adam_l2": 1e-3, "adamw": 1e-3}


def make_optimizer(name, groups, lr, wd=1e-4):
    """name: 'sgd' (momentum 0.9, coupled L2 -- the protocol the paper states),
    'adam_l2' (Adam with coupled L2 -- what the original LayeredNet/HybridNet scripts ran),
    'adamw' (decoupled weight decay)."""
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=wd)
    if name == "adam_l2":
        return torch.optim.Adam(groups, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    raise ValueError(name)


def layer_groups(model, base_lr, mult=None):
    """One optimiser param group per layer tag; lr = base_lr * mult.get(tag, 1)."""
    mult = mult or {}
    return [{"params": ps, "lr": base_lr * float(mult.get(tag, 1.0)), "tag": tag}
            for tag, ps in param_groups_by_layer(model).items()]


@torch.no_grad()
def evaluate(model, loader, head_slice):
    was = model.training
    model.eval()
    if hasattr(model, "set_record"):
        model.set_record(False)
    c = t = 0
    for x, y in loader:
        c += (model(x)[:, head_slice[0]:head_slice[1]].argmax(1) == y).sum().item()
        t += y.numel()
    model.train(was)
    if hasattr(model, "set_record"):
        model.set_record(True)
    return c / max(t, 1)


@torch.no_grad()
def layer_snapshot(model):
    snap = OrderedDict()
    for tag, ps in param_groups_by_layer(model).items():
        snap[tag] = torch.cat([p.detach().reshape(-1).float() for p in ps]).clone()
    return snap


def relative_change(a, b):
    return {k: float((b[k] - a[k]).norm() / a[k].norm().clamp_min(1e-12)) for k in a if k in b}


class PhaseTrackers:
    """Everything measured during a training phase, aggregated per epoch.

    gdc_every / gdc_n: per-sample GDC (Eq. 2) is measured every `gdc_every` optimiser steps on
    the first `gdc_n` samples of the current training batch, at the current weights (before the
    step). gdc_modes lists back-ends to run, e.g. ['vmap'] or ['vmap', 'loop_train'].
    """

    def __init__(self, model, layers, head_slice, gdc_every=25, gdc_n=64, gdc_modes=("vmap",),
                 gdc_chunk=16, loop_train_n=32, legacy=True, legacy_sketch=None, activation=True,
                 drift_batch=None, seed=0, legacy_pca_every=100):
        self.model, self.layers, self.sl = model, layers, head_slice
        self.gdc_every, self.gdc_n, self.loop_train_n = gdc_every, gdc_n, loop_train_n
        self.ps = {m: PerSampleGDC(model, layers, chunk=gdc_chunk, mode=m) for m in gdc_modes} if gdc_every else {}
        self.xs = (AcrossStepGDC(model, layers, sketch_dim=legacy_sketch, seed=seed, pca_every=legacy_pca_every)
                   if legacy else None)
        self.act = ActivationDiagnostics(layers) if activation else None
        self.drift_batch = drift_batch
        self.step = 0
        self._ps_ep = {m: {l: [] for l in layers} for m in self.ps}
        self.times = {}
        self.prev_snap = layer_snapshot(model)
        self.prev_drift_feats = self._drift_feats()

    @torch.no_grad()
    def _drift_feats(self):
        if self.drift_batch is None:
            return None
        was = self.model.training
        self.model.eval()
        if hasattr(self.model, "set_record"):
            self.model.set_record(False)
        _, f = self.model.forward_features(self.drift_batch)
        self.model.train(was)
        if hasattr(self.model, "set_record"):
            self.model.set_record(True)
        return {l: f[l].float().cpu() for l in self.layers if l in f}

    def pre_step(self, x, y):
        self.step += 1
        if not self.ps or (self.step - 1) % self.gdc_every != 0:
            return
        for m, tr in self.ps.items():
            n = self.loop_train_n if m == "loop_train" else self.gdc_n
            t0 = time.perf_counter()
            r = tr.measure(x[:n], y[:n], self.sl)
            self.times[f"gdc_{m}_s"] = self.times.get(f"gdc_{m}_s", 0.0) + time.perf_counter() - t0
            for l, v in r.items():
                if v["gdc"] is not None:
                    self._ps_ep[m][l].append(v["gdc"])

    def post_backward(self, feats):
        t0 = time.perf_counter()
        if self.xs is not None:
            self.xs.update()
        self.times["legacy_s"] = self.times.get("legacy_s", 0.0) + time.perf_counter() - t0
        if self.act is not None:
            self.act.update({l: feats[l] for l in self.layers if l in feats})

    def end_epoch(self):
        rec = {}
        for m in self.ps:
            rec[f"gdc_{m}"] = {l: (sum(v) / len(v) if v else None) for l, v in self._ps_ep[m].items()}
            rec[f"gdc_{m}_nmeas"] = {l: len(v) for l, v in self._ps_ep[m].items()}
            self._ps_ep[m] = {l: [] for l in self.layers}
        if self.xs is not None:
            rec.update({f"gdc_{k}": v for k, v in self.xs.epoch_values().items()})
        if self.act is not None:
            rec.update({f"act_{k}": v for k, v in self.act.epoch_values().items()})
        snap = layer_snapshot(self.model)
        rec["weight_rel_change"] = relative_change(self.prev_snap, snap)
        self.prev_snap = snap
        f = self._drift_feats()
        if f is not None and self.prev_drift_feats is not None:
            rec["cka_to_prev_epoch"] = {l: linear_cka(self.prev_drift_feats[l], f[l]) for l in f}
        self.prev_drift_feats = f
        return rec


def train_phase(model, loader, opt, epochs, head_slice, trackers=None, extra_loss=None,
                clip=None, eval_fn=None, log_prefix="", amp=False, eval_modules=(), zero_grad_none=True):
    """Train for `epochs` with a cosine schedule (stepped per epoch, as in the originals).
    Returns a list of per-epoch records."""
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []
    s0, s1 = head_slice
    use_amp = amp and next(model.parameters()).is_cuda
    for ep in range(epochs):
        model.train()
        for m in eval_modules:  # frozen layers keep BatchNorm running statistics fixed
            m.eval()
        t0 = time.perf_counter()
        tot, n = 0.0, 0
        for x, y in loader:
            if trackers is not None:
                trackers.pre_step(x, y)
            opt.zero_grad(set_to_none=zero_grad_none)  # False = pre-2.0 PyTorch default (zero tensors)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, feats = model.forward_features(x)
                loss = F.cross_entropy(logits[:, s0:s1].float(), y)
            if extra_loss is not None:
                loss = loss + extra_loss(model)
            loss.backward()
            if trackers is not None:
                trackers.post_backward(feats)
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            tot += float(loss.detach()) * y.numel()
            n += y.numel()
        sched.step()
        rec = {"epoch": ep + 1, "train_loss": tot / max(n, 1), "epoch_s": time.perf_counter() - t0}
        if trackers is not None:
            rec.update(trackers.end_epoch())
        if eval_fn is not None:
            rec.update(eval_fn())
        history.append(rec)
        msg = f"{log_prefix} ep{ep + 1:3d} loss={rec['train_loss']:.3f}"
        if "acc" in rec:
            msg += f" acc={rec['acc']:.3f}"
        print(msg, flush=True)
    return history


def head_slices(n_p1, n_p2):
    """Shared head of n_p1 + n_p2 logits; phase 1 uses [0, n_p1), phase 2 [n_p1, n_p1 + n_p2)."""
    return (0, n_p1), (n_p1, n_p1 + n_p2)
