"""Gradient Direction Coherence (GDC) and activation-space diagnostics.

Three gradient-space quantities are measured so the paper can report whichever it settles on,
and so reviewers can see they agree or disagree:

  per-sample  (Eq. 2 of the paper)  mean pairwise cosine of PER-SAMPLE gradients within a
               mini-batch, computed with the O(B) identity
                   GDC = (||sum_i u_i||^2 - n) / (n (n - 1)),   u_i = g_i / ||g_i||.
               Samples whose gradient at a layer is exactly 0 (e.g. an MoE expert the sample
               was not routed to) are excluded for that layer.
               mode 'vmap'      : torch.func per-sample gradients, BatchNorm in eval mode
                                  (running statistics), dropout off. Fast; default.
               mode 'loop_eval' : same quantity via a Python loop (fallback for models vmap
                                  cannot handle).
               mode 'loop_train': BatchNorm in TRAIN mode (batch statistics, so the per-sample
                                  gradient includes cross-sample coupling); running stats are
                                  restored afterwards. Use as a robustness check.

  xstep_raw   coherence of the whole-batch gradient direction ACROSS the last W optimiser steps
               (no projection).
  legacy      exactly what every original script computed: whole-batch gradient directions,
               projected onto the top-K PCA directions of the last `buf` gradients (refit every
               `pca_every` steps), mean pairwise cosine over the last W projected vectors.
               Reported both per epoch and as the cumulative running mean the originals used.
"""
from collections import defaultdict, deque

import torch
import torch.nn as nn
import torch.nn.functional as F


def _layer_param_names(model, layers):
    out = {l: [] for l in layers}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        tag = model.layer_of(n)
        if tag in out:
            out[tag].append(n)
    return {l: v for l, v in out.items() if v}


def _set_record(model, flag):
    if hasattr(model, "set_record"):
        model.set_record(flag)


def gdc_from_sum(S: torch.Tensor, n: int):
    if n < 2:
        return None
    return float(((S @ S) - n) / (n * (n - 1)))


# --------------------------------------------------------------------------- per-sample (Eq. 2)
class PerSampleGDC:
    def __init__(self, model, layers, chunk=16, mode="vmap"):
        self.model, self.chunk, self.mode = model, chunk, mode
        self.pnames = _layer_param_names(model, layers)
        self.layers = [l for l in layers if l in self.pnames]
        self.used_mode = None

    # -- per-sample gradient back-ends; each returns {param_name: [c, *shape]} for one chunk
    def _grads_vmap(self, xc, yc, sl):
        from torch.func import functional_call, grad, vmap
        model = self.model
        names = [n for l in self.layers for n in self.pnames[l]]
        params = dict(model.named_parameters())
        tr = {n: params[n].detach() for n in names}
        rest = {n: p.detach() for n, p in params.items() if n not in tr}
        bufs = {n: b.detach() for n, b in model.named_buffers()}

        def loss_fn(trp, xi, yi):
            out = functional_call(model, {**rest, **bufs, **trp}, (xi.unsqueeze(0),))
            return F.cross_entropy(out[:, sl[0]:sl[1]], yi.unsqueeze(0))

        return vmap(grad(loss_fn), in_dims=(None, 0, 0))(tr, xc, yc)

    def _grads_loop_eval(self, xc, yc, sl):
        names = [n for l in self.layers for n in self.pnames[l]]
        params = dict(self.model.named_parameters())
        plist = [params[n] for n in names]
        out = {n: [] for n in names}
        for i in range(xc.shape[0]):
            loss = F.cross_entropy(self.model(xc[i:i + 1])[:, sl[0]:sl[1]], yc[i:i + 1])
            gs = torch.autograd.grad(loss, plist, allow_unused=True)
            for n, g, p in zip(names, gs, plist):
                out[n].append(torch.zeros_like(p) if g is None else g)
        return {n: torch.stack(v) for n, v in out.items()}

    def _grads_loop_train(self, x, y, sl):
        model = self.model
        names = [n for l in self.layers for n in self.pnames[l]]
        params = dict(model.named_parameters())
        plist = [params[n] for n in names]
        saved = {n: b.detach().clone() for n, b in model.named_buffers()}
        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()
        losses = F.cross_entropy(model(x)[:, sl[0]:sl[1]], y, reduction="none")
        out = {n: [] for n in names}
        for i in range(x.shape[0]):
            gs = torch.autograd.grad(losses[i], plist, retain_graph=i < x.shape[0] - 1, allow_unused=True)
            for n, g, p in zip(names, gs, plist):
                out[n].append(torch.zeros_like(p) if g is None else g)
        with torch.no_grad():
            for n, b in model.named_buffers():
                b.copy_(saved[n])
        return {n: torch.stack(v) for n, v in out.items()}

    def measure(self, x, y, head_slice):
        """Per-sample GDC per layer on batch (x, y). Leaves model weights, .grad and BN
        statistics untouched and restores train/eval mode."""
        model = self.model
        was_training = model.training
        _set_record(model, False)
        S = {l: None for l in self.layers}
        n = {l: 0 for l in self.layers}
        norm_sum = {l: 0.0 for l in self.layers}
        try:
            if self.mode == "loop_train":
                chunks = [(x, y)]
            else:
                model.eval()
                chunks = [(x[i:i + self.chunk], y[i:i + self.chunk]) for i in range(0, x.shape[0], self.chunk)]
            for xc, yc in chunks:
                if self.mode == "loop_train":
                    g = self._grads_loop_train(xc, yc, head_slice)
                    self.used_mode = "loop_train"
                elif self.mode == "vmap":
                    try:
                        g = self._grads_vmap(xc, yc, head_slice)
                        self.used_mode = "vmap"
                    except Exception as e:  # pragma: no cover - model specific
                        print(f"  [gdc] vmap failed ({type(e).__name__}: {e}); falling back to loop_eval")
                        self.mode = "loop_eval"
                        g = self._grads_loop_eval(xc, yc, head_slice)
                        self.used_mode = "loop_eval"
                else:
                    g = self._grads_loop_eval(xc, yc, head_slice)
                    self.used_mode = "loop_eval"
                for l in self.layers:
                    v = torch.cat([g[nm].reshape(g[nm].shape[0], -1) for nm in self.pnames[l]], 1).float()
                    nr = v.norm(dim=1)
                    ok = nr > 1e-12
                    u = v[ok] / nr[ok, None]
                    s = u.sum(0)
                    S[l] = s if S[l] is None else S[l] + s
                    n[l] += int(ok.sum())
                    norm_sum[l] += float(nr[ok].sum())
                del g
        finally:
            model.train(was_training)
            _set_record(model, True)
        res = {}
        for l in self.layers:
            res[l] = {"gdc": gdc_from_sum(S[l], n[l]) if S[l] is not None else None,
                      "n": n[l],
                      "mean_grad_norm": norm_sum[l] / max(n[l], 1)}
        return res


# --------------------------------------------------------------------------- across-step (legacy + raw)
class AcrossStepGDC:
    def __init__(self, model, layers, K=16, buf=150, pca_every=100, W=40, sketch_dim=None, seed=0):
        self.model = model
        self.pnames = _layer_param_names(model, layers)
        self.layers = [l for l in layers if l in self.pnames]
        self.K, self.pca_every, self.W = K, pca_every, W
        params = dict(model.named_parameters())
        self.params = {l: [params[n] for n in self.pnames[l]] for l in self.layers}
        self.sketch = {}
        g = torch.Generator().manual_seed(1000 + seed)
        for l in self.layers:
            D = sum(p.numel() for p in self.params[l])
            if sketch_dim is not None and D > sketch_dim:
                dev = self.params[l][0].device
                self.sketch[l] = torch.randperm(D, generator=g)[:sketch_dim].to(dev)
        self.raw_buf = {l: deque(maxlen=buf) for l in self.layers}
        self.proj_buf = {l: deque(maxlen=W) for l in self.layers}
        self.unit_buf = {l: deque(maxlen=W) for l in self.layers}
        self.V = {l: None for l in self.layers}
        self.step = 0
        self.cum = defaultdict(lambda: [0.0, 0])
        self.ep = defaultdict(lambda: [0.0, 0])

    def _vec(self, l):
        parts = [p.grad.detach().reshape(-1) for p in self.params[l] if p.grad is not None]
        if not parts:
            return None
        v = torch.cat(parts).float()
        if l in self.sketch:
            v = v[self.sketch[l]]
        nv = v.norm()
        return None if nv < 1e-10 else v / nv

    @staticmethod
    def _pair_mean(buf):
        m = len(buf)
        if m < 5:
            return None
        s = torch.stack(list(buf)).sum(0)
        return float(((s @ s) - m) / (m * (m - 1)))

    @torch.no_grad()
    def update(self):
        """Call after loss.backward() and before optimizer.step()."""
        self.step += 1
        for l in self.layers:
            v = self._vec(l)
            if v is None:
                continue
            self.unit_buf[l].append(v)
            r = self._pair_mean(self.unit_buf[l])
            if r is not None:
                self._acc("xstep_raw", l, r)
            self.raw_buf[l].append(v)
            if self.step % self.pca_every == 0 and len(self.raw_buf[l]) >= max(self.K + 1, 10):
                X = torch.stack(list(self.raw_buf[l]))
                X = X - X.mean(0, keepdim=True)
                try:
                    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
                    self.V[l] = Vh[:self.K]
                except RuntimeError:
                    pass
            if self.V[l] is not None:
                pr = self.V[l] @ v
                pn = pr.norm()
                self.proj_buf[l].append(pr / pn if pn > 1e-10 else pr)
            r = self._pair_mean(self.proj_buf[l])
            if r is not None:
                self._acc("legacy", l, r)

    def _acc(self, kind, l, val):
        c = self.cum[(kind, l)]; c[0] += val; c[1] += 1
        e = self.ep[(kind, l)]; e[0] += val; e[1] += 1

    def epoch_values(self, reset=True):
        out = {"xstep_raw": {}, "legacy": {}, "legacy_cumulative": {}}
        for l in self.layers:
            for kind in ("xstep_raw", "legacy"):
                s, c = self.ep[(kind, l)]
                out[kind][l] = s / c if c else None
            s, c = self.cum[("legacy", l)]
            out["legacy_cumulative"][l] = s / c if c else None
        if reset:
            self.ep = defaultdict(lambda: [0.0, 0])
        return out


# --------------------------------------------------------------------------- activation space (App. D)
class ActivationDiagnostics:
    """Per-step activation statistics on the training batch:
       act_gdc        cosine of batch-mean activation at step t vs step t-1 (Eq. 10)
       subspace_r2    APS-style R^2 of the batch in the top-K PCA subspace of the preceding
                      `window` activations (Eq. 11), every `r2_every` steps
       within_raw     mean pairwise cosine of individual activations within the batch
       within_centered same after subtracting the batch mean (the 'closer per-sample analogue'
                      the paper says is untested)."""

    def __init__(self, layers, K=16, window=512, r2_every=10):
        self.layers, self.K, self.window, self.r2_every = layers, K, window, r2_every
        self.prev_mean = {}
        self.ring = {l: deque() for l in layers}
        self.ring_n = {l: 0 for l in layers}
        self.ep = defaultdict(lambda: [0.0, 0])
        self.step = 0

    @staticmethod
    def _within(a):
        nr = a.norm(dim=1)
        ok = nr > 1e-12
        u = a[ok] / nr[ok, None]
        m = u.shape[0]
        if m < 2:
            return None
        s = u.sum(0)
        return float(((s @ s) - m) / (m * (m - 1)))

    @torch.no_grad()
    def update(self, feats):
        self.step += 1
        for l in self.layers:
            a = feats[l].detach().float()
            mu = a.mean(0)
            if l in self.prev_mean:
                c = F.cosine_similarity(mu, self.prev_mean[l], dim=0)
                self._acc("act_gdc", l, float(c))
            self.prev_mean[l] = mu
            w = self._within(a)
            if w is not None:
                self._acc("within_raw", l, w)
            w = self._within(a - mu)
            if w is not None:
                self._acc("within_centered", l, w)
            if self.step % self.r2_every == 0 and self.ring_n[l] >= max(4 * self.K, 64):
                X = torch.cat(list(self.ring[l]))
                m = X.mean(0)
                _, _, Vh = torch.linalg.svd(X - m, full_matrices=False)
                V = Vh[:self.K]
                d = a - m
                r2 = ((d @ V.T).pow(2).sum(1) / (d.pow(2).sum(1) + 1e-10)).mean()
                self._acc("subspace_r2", l, float(r2))
            self.ring[l].append(a)
            self.ring_n[l] += a.shape[0]
            while self.ring_n[l] - self.ring[l][0].shape[0] >= self.window:
                self.ring_n[l] -= self.ring[l].popleft().shape[0]

    def _acc(self, kind, l, v):
        e = self.ep[(kind, l)]; e[0] += v; e[1] += 1

    def epoch_values(self, reset=True):
        out = defaultdict(dict)
        for (kind, l), (s, c) in self.ep.items():
            out[kind][l] = s / c if c else None
        if reset:
            self.ep = defaultdict(lambda: [0.0, 0])
        return dict(out)
