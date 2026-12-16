"""E7 - 20-task Split-CIFAR-100 (Appendix G / Table 8), multi-seed, with fixed baselines.

ResNet-18, task-incremental evaluation (each task's 5 logits), SGD lr 0.05 momentum 0.9 wd 1e-4,
cosine per task, 10 epochs per task, grad-clip 1.0 (as the original script).

Strategies: uniform | ewc (one run per --ewc_lambdas value) | aps_lr | aps_proj | er
Fixes vs the original script:
  * EWC Fisher is the exact per-sample Fisher on the CURRENT task's 5 logits (original: 100-way
    softmax, squared batch-mean gradients divided by sample count), and lambda is swept.
  * APS-LR measures APS on a held-out validation split of the task's TRAINING data (original:
    on the test set) and fits bases on un-augmented training images.
  * Experience replay (20 images/class reservoir) added as a standard reference point.
Also logs, after every task, task-0 APS per layer under the task-0 basis (where forgetting
appears over a long sequence), class-incremental accuracy, and wall time per strategy.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import base_parser, dataset_for, finish_args  # noqa: E402
from common.data import Loader, load_dataset, split_train_val, to_input  # noqa: E402
from common.models import ResNet18CIFAR, SplitHead, to_separate_heads  # noqa: E402
from common.scores import APS, extract, linear_probe  # noqa: E402
from common.silence import make_variant  # noqa: E402
from common.utils import already_done, result_path, save_json, set_seed  # noqa: E402

CPT = 5


class EWC:
    def __init__(self, lam):
        self.lam, self.terms = lam, []

    def consolidate(self, model, ds, sl, n_samples=512, chunk=16, seed=0):
        """Exact per-sample (true) Fisher: E_x E_{y~p(.|x)} [grad log p(y|x)]^2 on the task's logits."""
        from torch.func import functional_call, grad, vmap
        model.eval()
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(ds), generator=g)[:n_samples].to(ds.device)
        x_all = to_input(ds.x[idx], ds.norm)
        params = {n: p.detach() for n, p in model.named_parameters()}
        bufs = {n: b.detach() for n, b in model.named_buffers()}
        fisher = {n: torch.zeros_like(p) for n, p in params.items()}

        def logp(p, xi, yi):
            out = functional_call(model, {**p, **bufs}, (xi.unsqueeze(0),))[:, sl[0]:sl[1]]
            return -F.cross_entropy(out, yi.unsqueeze(0))  # = log p(yi | xi)

        with torch.no_grad():
            probs = F.softmax(model(x_all)[:, sl[0]:sl[1]], 1)
        ys = torch.multinomial(probs.cpu(), 1, generator=g).squeeze(1).to(probs.device)
        for i in range(0, len(idx), chunk):
            gs = vmap(grad(logp), in_dims=(None, 0, 0))(params, x_all[i:i + chunk], ys[i:i + chunk])
            for n in fisher:
                fisher[n] += gs[n].pow(2).sum(0)
        for n in fisher:
            fisher[n] /= len(idx)
        self.terms.append(({n: p.clone() for n, p in params.items()}, fisher))
        model.train()

    def penalty(self, model):
        if not self.terms:
            return 0.0
        tot = 0.0
        for mean, fisher in self.terms:
            for n, p in model.named_parameters():
                tot = tot + (fisher[n] * (p - mean[n]).pow(2)).sum()
        return 0.5 * self.lam * tot


class Replay:
    def __init__(self, capacity, device, seed):
        self.cap, self.n_seen = capacity, 0
        self.x = self.y = self.t = None
        self.rng = np.random.default_rng(seed)
        self.device = device

    def add(self, x_u8, y, t):
        for i in range(len(y)):
            if self.x is None:
                self.x = torch.empty((self.cap,) + tuple(x_u8.shape[1:]), dtype=torch.uint8, device=self.device)
                self.y = torch.empty(self.cap, dtype=torch.long, device=self.device)
                self.t = torch.empty(self.cap, dtype=torch.long, device=self.device)
            if self.n_seen < self.cap:
                j = self.n_seen
            else:
                j = int(self.rng.integers(0, self.n_seen + 1))
            if j < self.cap:
                self.x[j], self.y[j], self.t[j] = x_u8[i], y[i], t
            self.n_seen += 1

    def sample(self, n, gen):
        size = min(self.n_seen, self.cap)
        idx = torch.randint(0, size, (n,), generator=gen).to(self.device)
        return self.x[idx], self.y[idx], self.t[idx]


class LogitReplay(Replay):
    """DER-style buffer: reservoir over examples, each stored with the model's task logits at the end of its
    own task (a task-end variant of Dark Experience Replay; the original stores logits during training)."""

    def add_with_logits(self, x_u8, y, t, logits):
        if getattr(self, "l", None) is None:
            self.l = torch.empty((self.cap, logits.shape[1]), dtype=torch.float32, device=self.device)
        for i in range(len(y)):
            if self.x is None:
                self.x = torch.empty((self.cap,) + tuple(x_u8.shape[1:]), dtype=torch.uint8, device=self.device)
                self.y = torch.empty(self.cap, dtype=torch.long, device=self.device)
                self.t = torch.empty(self.cap, dtype=torch.long, device=self.device)
            j = self.n_seen if self.n_seen < self.cap else int(self.rng.integers(0, self.n_seen + 1))
            if j < self.cap:
                self.x[j], self.y[j], self.t[j], self.l[j] = x_u8[i], y[i], t, logits[i]
            self.n_seen += 1

    def sample_logits(self, n, gen):
        size = min(self.n_seen, self.cap)
        idx = torch.randint(0, size, (n,), generator=gen).to(self.device)
        return self.x[idx], self.t[idx], self.l[idx]


def fit_subset(ds, n, seed):
    """Seeded random subset of at most n examples. split_train_val returns sets grouped by class, so a prefix
    (the first n) can contain a single class when n < len(ds)."""
    g = torch.Generator().manual_seed(seed)
    sel = torch.randperm(len(ds), generator=g)[:n]
    return ds.take(sel.to(ds.x.device))


def lwf_loss(student_logits, teacher_logits, n_old, T=2.0):
    """Knowledge distillation on every old task's own logits (task-IL LwF), averaged over old tasks."""
    s = student_logits[:, :n_old * CPT].view(-1, n_old, CPT)
    t_ = teacher_logits[:, :n_old * CPT].view(-1, n_old, CPT)
    return (F.kl_div(F.log_softmax(s / T, -1), F.softmax(t_ / T, -1), reduction="none").sum(-1).mean()) * T * T


def task_logits(logits, t_ids):
    return logits.view(logits.shape[0], -1, CPT)[torch.arange(logits.shape[0], device=logits.device), t_ids]


@torch.no_grad()
def eval_tasks(model, tests, upto, norm):
    model.eval()
    til, cil = [], []
    for j in range(upto + 1):
        c = cc = n = 0
        for x, y in Loader(tests[j], 512, False, False, norm=norm):
            lo = model(x)
            c += (lo[:, j * CPT:(j + 1) * CPT].argmax(1) == y).sum().item()
            cc += (lo[:, :(upto + 1) * CPT].argmax(1) == y + j * CPT).sum().item()
            n += y.numel()
        til.append(c / n)
        cil.append(cc / n)
    model.train()
    return til, cil


def make_task_optimizer(spec, groups, sgd_lr, adam_lr):
    """spec = name:wd. sgd = SGD momentum 0.9 with coupled L2 (the E7 default, sgd:1e-4);
    adam | adam_l2 | adam_l2_masked | adam_l2_silent_only | adamw as in common.silence."""
    name, wd = spec.split(":")
    wd = float(wd)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=sgd_lr, momentum=0.9, weight_decay=wd), sgd_lr
    for g_ in groups:
        g_["lr"] = adam_lr
    return make_variant(name, groups, adam_lr, wd, lam_ref=wd if wd > 0 else 5e-4), adam_lr


def run(strategy, lam, tasks_tr, tasks_val, tests, norm, args, seed, device, opt_spec="sgd:1e-4", head="shared",
        probe=False, setting="task"):
    """head: 'shared' (one 100-way Linear, task logits sliced; the original) or 'separate' (one 5-way head
    per task; heads of other tasks are out of the graph, so their .grad stays None and no optimiser
    touches them -- except under ER, where replayed tasks' heads get real gradients).

    setting: 'task' (task-incremental: each task's loss and evaluation on its own CPT logits; the default) or
    'class' (class-incremental: the loss is cross-entropy over all classes seen so far, ER replays with the same
    loss, DER matches the stored logits of the classes seen when the example was stored, and the reported
    accuracy is over all seen classes). In 'class' old rows get real gradients, so old-head erasure cannot
    happen; rows of FUTURE classes still get zero gradients (use head='shared_reinit' to remove that part)."""
    if setting not in ("task", "class"):
        raise ValueError(setting)
    if setting == "class" and (strategy not in ("uniform", "er", "der") or head == "separate"):
        raise ValueError("class-incremental mode supports uniform / er / der with a shared or shared_reinit head")
    set_seed(seed)
    n_tasks = len(tasks_tr)
    model = ResNet18CIFAR(n_tasks * CPT).to(device)
    if head == "separate":
        to_separate_heads(model, [CPT] * n_tasks)
    head_end_of_task = {}
    layers = model.LAYERS
    acc, cil_acc, cil_final, t0all = [], [], None, time.perf_counter()
    ewc = EWC(lam) if strategy == "ewc" else None
    buf = Replay(args.replay_size, device, seed) if strategy == "er" else None
    dbuf = LogitReplay(args.replay_size, device, seed) if strategy == "der" else None
    teacher = None
    gen = torch.Generator().manual_seed(seed * 7 + 3)
    aps_task0, aps0_trace = None, []
    aps_bases, aps_baseline = None, None
    proj_V, task_start = None, None
    times = []
    opt_state = getattr(args, "opt_state", "reset")
    if opt_state not in ("reset", "keep"):
        raise ValueError(opt_state)
    opt = None
    for t in range(n_tasks):
        ts = time.perf_counter()
        sl = (t * CPT, (t + 1) * CPT)
        if opt is None or opt_state == "reset":
            # default: a new optimiser (fresh moment estimates) at every task
            groups = [{"params": ps, "lr": args.lr, "tag": tag}
                      for tag, ps in _group_by_top(model).items()]
            opt, task_lr = make_task_optimizer(opt_spec, groups, args.lr, getattr(args, "adam_lr", 1e-3))
        else:
            # 'keep': one optimiser for the whole run, moment estimates carried across task boundaries;
            # only the per-task cosine schedule restarts from the base lr
            for g_ in opt.param_groups:
                g_["lr"] = g_["initial_lr"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        if isinstance(model.classifier, SplitHead):
            model.classifier.active = None if strategy in ("er", "der", "lwf") else t
        if head == "shared_reinit":
            # control: give each task fresh head rows at its start (under coupled Adam the rows of future tasks
            # decay towards 0 while they wait, because they receive zero gradients)
            with torch.no_grad():
                Wt, bt = _task_head(model, t)
                Wt.normal_(0, 0.01, generator=None)
                bt.zero_()
        loader = Loader(tasks_tr[t], args.batch, True, True, seed=seed * 1000 + t, drop_last=True)
        if strategy == "aps_proj" and t > 0:
            task_start = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("layer2.")}
        for ep in range(args.epochs):
            model.train()
            for x, y in loader:
                opt.zero_grad(set_to_none=True)
                out = model(x)
                if setting == "class":
                    loss = F.cross_entropy(out[:, :sl[1]], y + sl[0])
                else:
                    loss = F.cross_entropy(out[:, sl[0]:sl[1]], y)
                if ewc is not None:
                    loss = loss + ewc.penalty(model)
                if buf is not None and buf.n_seen > 0:
                    xr, yr, tr = buf.sample(args.replay_batch, gen)
                    xr = to_input(xr, norm, gen, augment=True)
                    if setting == "class":
                        loss = loss + F.cross_entropy(model(xr)[:, :sl[1]], yr + tr * CPT)
                    else:
                        loss = loss + F.cross_entropy(task_logits(model(xr), tr), yr)
                if dbuf is not None and dbuf.n_seen > 0:
                    xr, tr, lr_ = dbuf.sample_logits(args.replay_batch, gen)
                    xr = to_input(xr, norm, gen, augment=True)
                    if setting == "class":
                        # stored logits cover all classes; match those seen when the example was stored
                        m = (torch.arange(lr_.shape[1], device=device)[None] < ((tr + 1) * CPT)[:, None]).float()
                        d2 = (model(xr) - lr_).pow(2) * m
                        loss = loss + args.der_alpha * d2.sum() / m.sum()
                    else:
                        loss = loss + args.der_alpha * F.mse_loss(task_logits(model(xr), tr), lr_)
                if teacher is not None:
                    with torch.no_grad():
                        tl = teacher(x)
                    loss = loss + args.lwf_alpha * lwf_loss(out, tl, t)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if strategy == "aps_proj" and t > 0 and proj_V is not None:
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in task_start and p.dim() >= 2 and p.shape[0] == proj_V.shape[1]:
                                d = (p - task_start[n]).reshape(p.shape[0], -1)
                                d = d - proj_V.T @ (proj_V @ d)
                                p.copy_(task_start[n] + d.view_as(p))
            sched.step()
            if strategy == "aps_lr" and t > 0 and aps_bases is not None:
                cur = extract(model, Loader(tasks_val[t], 512, False, False, norm=norm), None, layers)
                # Cosine value for the NEXT epoch, computed explicitly. Using sched.get_last_lr()[0] here
                # (as before) compounds: CosineAnnealingLR is chainable, so a modified group lr is carried
                # into the next step, and get_last_lr()[0] is the first group's (stem's) already-scaled lr.
                # Over 10 epochs that collapsed every APS-modulated group far below the schedule.
                base = task_lr * 0.5 * (1 + math.cos(math.pi * (ep + 1) / args.epochs))
                for g_ in opt.param_groups:
                    tag = g_["tag"]
                    if tag in aps_bases:
                        ratio = float(aps_bases[tag].score(cur["feats"][tag]).mean()) / max(aps_baseline[tag], 1e-6)
                        g_["lr"] = base * max(args.aps_beta, min(1.0, ratio))
        with torch.no_grad():
            Wt, bt = _task_head(model, t)
            head_end_of_task[t] = float(torch.cat([Wt.flatten(), bt]).norm())
        if buf is not None:
            buf.add(tasks_tr[t].x, tasks_tr[t].y, t)
        if dbuf is not None:
            with torch.no_grad():
                was = model.training
                model.eval()
                if setting == "class":
                    lo = torch.cat([model(xb) for xb, _ in Loader(tasks_tr[t], 512, False, False, norm=norm)])
                else:
                    lo = torch.cat([task_logits(model(xb), torch.full((len(yb),), t, device=device,
                                                                      dtype=torch.long))
                                    for xb, yb in Loader(tasks_tr[t], 512, False, False, norm=norm)])
                model.train(was)
            dbuf.add_with_logits(tasks_tr[t].x, tasks_tr[t].y, t, lo.float())
        if strategy == "lwf":
            import copy as _copy
            teacher = _copy.deepcopy(model).eval()
            for p_ in teacher.parameters():
                p_.requires_grad_(False)
        if ewc is not None:
            ewc.consolidate(model, tasks_tr[t], sl, seed=seed * 100 + t)
        fitset = fit_subset(tasks_tr[t], 3000, seed * 100 + t)
        if strategy in ("aps_lr", "aps_proj"):
            f = extract(model, Loader(fitset, 512, False, False, norm=norm), None, layers)
            aps_bases = {l: APS(32).fit(f["feats"][l]) for l in layers}
            v = extract(model, Loader(tasks_val[t], 512, False, False, norm=norm), None, layers)
            aps_baseline = {l: float(aps_bases[l].score(v["feats"][l]).mean()) for l in layers}
            if strategy == "aps_proj":
                proj_V = aps_bases["layer2"].V.to(device)
        if t == 0:
            f0 = extract(model, Loader(fitset, 512, False, False, norm=norm), None, layers)
            aps_task0 = {l: APS(32).fit(f0["feats"][l]) for l in layers}
        e0 = extract(model, Loader(tests[0], 512, False, False, norm=norm), None, layers)
        aps0_trace.append({l: float(aps_task0[l].score(e0["feats"][l]).mean()) for l in layers})
        til, cil = eval_tasks(model, tests, t, norm)
        if t == n_tasks - 1:
            v_til, v_cil = eval_tasks(model, tasks_val, t, norm)   # held-out train split: for choosing lambda
            final_val = v_cil if setting == "class" else v_til
        acc.append(til)
        cil_acc.append(cil)
        cil_final = cil
        times.append(time.perf_counter() - ts)
        print(f"[e7|{strategy}{'' if lam is None else f' l={lam:g}'}|s{seed}] T{t + 1:2d} cur={til[-1]:.3f} "
              f"avg={np.mean(til):.3f} ({times[-1]:.0f}s)", flush=True)
    extra = {}
    with torch.no_grad():
        ratios = []
        for j in range(n_tasks):
            Wj, bj = _task_head(model, j)
            ratios.append(float(torch.cat([Wj.flatten(), bj]).norm()) / max(head_end_of_task[j], 1e-12))
    extra["old_head_norm_ratio"] = ratios
    if probe:
        # Per-task linear probe on the final backbone (layer4 features): task-IL accuracy with the head refit.
        pr = []
        for j in range(n_tasks):
            fit = fit_subset(tasks_tr[j], 3000, seed * 100 + j)
            extra.setdefault("probe_fit_n", []).append(len(fit))
            fa = extract(model, Loader(fit, 512, False, False, norm=norm), None, ["layer4"])
            ta = extract(model, Loader(tests[j], 512, False, False, norm=norm), None, ["layer4"])
            pr.append(linear_probe(fa["feats"]["layer4"], fa["y"], ta["feats"]["layer4"], ta["y"], seed=seed)[0])
        extra["probe_acc_final"] = pr
        extra["final_avg_probe"] = float(np.mean(pr))
    if setting == "class" and isinstance(model.classifier, torch.nn.Linear):
        extra["cil_bias"] = cil_bias_diagnostics(model, tests, n_tasks - 1, norm)
    extra["setting"] = setting
    extra["task_il_accuracy_matrix"] = acc
    extra["task_il_final_avg"] = float(np.mean(acc[-1]))
    extra["class_il_accuracy_matrix"] = cil_acc
    if setting == "class":
        # the headline metric and the forgetting measures use class-IL accuracy (all seen classes)
        acc = cil_acc
    final = acc[-1]
    forget_max = [max(acc[i][j] for i in range(j, n_tasks - 1)) - final[j] for j in range(n_tasks - 1)]
    forget_first = [acc[j][j] - final[j] for j in range(n_tasks - 1)]
    return {"accuracy_matrix": acc, "final_avg_acc": float(np.mean(final)),
            "final_avg_acc_val": float(np.mean(final_val)),
            "mean_forgetting_max": float(np.mean(forget_max)) if forget_max else None,
            "mean_forgetting_first": float(np.mean(forget_first)) if forget_first else None,
            "bwt": float(np.mean([-f for f in forget_first])) if forget_first else None,
            "class_il_final_avg": float(np.mean(cil_final)),
            "task0_aps_trace": aps0_trace, "time_per_task_s": times,
            "total_time_s": time.perf_counter() - t0all, "opt_spec": opt_spec, "head": head, **extra}


@torch.no_grad()
def cil_bias_diagnostics(model, tests, upto, norm):
    """Recency bias of the final class-incremental classifier (evaluation only; training is unchanged).

    Over the classes seen so far (rows 0 .. (upto+1)*CPT of the shared output layer):
      row_norm_by_task  mean L2 norm of each task's weight rows; bias_by_task  mean bias of each task's rows
      acc               class-IL accuracy (as reported)
      acc_wa            weight aligning (Zhao et al., 2020): the newest task's rows (weights and biases) scaled by
                        mean old-row norm / mean new-row norm
      acc_unit          every row scaled to unit norm and biases dropped (removes all norm and bias differences)
      recency           fraction of test predictions that fall in the newest task's classes (1/(upto+1) if
                        unbiased and balanced), plain and after weight aligning
    """
    model.eval()
    C = (upto + 1) * CPT
    W, b = model.classifier.weight[:C], model.classifier.bias[:C]
    norms = W.norm(dim=1)
    new = slice(upto * CPT, C)
    g = (norms[:upto * CPT].mean() / norms[new].mean()).item() if upto > 0 else 1.0
    Wa, ba = W.clone(), b.clone()
    Wa[new] *= g
    ba[new] *= g
    Wu = W / norms[:, None].clamp_min(1e-12)
    hits = {"acc": 0, "acc_wa": 0, "acc_unit": 0}
    rec = {"recency": 0, "recency_wa": 0}
    n = 0
    for j in range(upto + 1):
        for x, y in Loader(tests[j], 512, False, False, norm=norm):
            _, f = model.forward_features(x)
            h = f["layer4"]
            yy = y + j * CPT
            p = (h @ W.T + b).argmax(1)
            pa = (h @ Wa.T + ba).argmax(1)
            pu = (h @ Wu.T).argmax(1)
            hits["acc"] += (p == yy).sum().item()
            hits["acc_wa"] += (pa == yy).sum().item()
            hits["acc_unit"] += (pu == yy).sum().item()
            rec["recency"] += (p >= upto * CPT).sum().item()
            rec["recency_wa"] += (pa >= upto * CPT).sum().item()
            n += y.numel()
    model.train()
    out = {k: v / n for k, v in {**hits, **rec}.items()}
    out["wa_gamma"] = g
    out["row_norm_by_task"] = [float(norms[j * CPT:(j + 1) * CPT].mean()) for j in range(upto + 1)]
    out["bias_by_task"] = [float(b[j * CPT:(j + 1) * CPT].mean()) for j in range(upto + 1)]
    return out


def _task_head(model, j):
    c = model.classifier
    if isinstance(c, SplitHead):
        return c.heads[j].weight, c.heads[j].bias
    return c.weight[j * CPT:(j + 1) * CPT], c.bias[j * CPT:(j + 1) * CPT]


def _group_by_top(model):
    out = {}
    for n, p in model.named_parameters():
        out.setdefault(n.split(".")[0], []).append(p)
    return out


def main():
    ap = base_parser(__doc__)
    ap.set_defaults(seeds=[0, 1, 2])
    ap.add_argument("--strategies", nargs="+", default=["uniform", "ewc", "aps_lr", "aps_proj", "er"])
    ap.add_argument("--ewc_lambdas", type=float, nargs="+", default=[100.0, 1000.0, 10000.0])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--aps_beta", type=float, default=0.5)
    ap.add_argument("--replay_size", type=int, default=2000)
    ap.add_argument("--replay_batch", type=int, default=32)
    ap.add_argument("--n_tasks", type=int, default=20)
    args = finish_args(ap.parse_args())
    if args.smoke:
        args.epochs, args.n_tasks, args.batch, args.ewc_lambdas = 1, 3, 32, [100.0]
    ds = dataset_for("cifar100", args.smoke)
    tr = load_dataset(ds, args.data_root, True, args.device)
    te = load_dataset(ds, args.data_root, False, args.device)
    tasks_tr, tasks_val, tests = [], [], []
    for t in range(args.n_tasks):
        cls = list(range(t * CPT, (t + 1) * CPT))
        a, v = split_train_val(tr.classes_subset(cls), 0.1)
        tasks_tr.append(a)
        tasks_val.append(v)
        tests.append(te.classes_subset(cls))
    for strategy in args.strategies:
        lams = args.ewc_lambdas if strategy == "ewc" else [None]
        for lam in lams:
            name = strategy if lam is None else f"ewc_l{lam:g}"
            for seed in args.seeds:
                path = result_path(args.out, "e7_split_cifar100", name, f"s{seed}")
                if already_done(path, args.overwrite):
                    continue
                r = run(strategy, lam, tasks_tr, tasks_val, tests, tr.norm, args, seed, args.device)
                save_json({"experiment": "e7_split_cifar100", "strategy": name, "seed": seed,
                           "epochs_per_task": args.epochs, "lr": args.lr, "n_tasks": args.n_tasks, **r}, path)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
