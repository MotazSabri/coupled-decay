"""E14 - Pretrained ViT on Split CIFAR-100: does coupled Adam decay also cost a pretrained backbone?

Two modes:
  --mode finetune  full fine-tuning of a timm ViT (default ViT-S/16, ImageNet-pretrained) at 224 px, bf16 autocast,
                   grad-clip 1.0, random crop + flip at 32 px before resizing.
  --mode frozen    backbone frozen; only the linear head is trained, on cached CLS features of un-augmented images.
                   No feature drift is possible, so every change in accuracy after a task ends is in the head.

Protocol (both modes): Split CIFAR-100 in natural class order, --cpt classes per task (default 10 -> 10 tasks),
  --setting task  (task-IL: loss and evaluation on the task's own logits) or class (class-IL: all seen classes),
  --heads shared  (one 100-way Linear; logits sliced per task, so inactive rows get ZERO gradients)
          shared_reinit (each task's rows re-initialised at its start: removes pre-erasure of future rows),
  --opts name:wd  adam:0 | adam_l2:<wd> | adam_l2_masked:<wd> | adamw:<wd> | sgd:<wd>  (as E13),
  --opt_state reset (new optimiser per task, default) | keep (one optimiser, moments carried across tasks),
  --strategies uniform (fine-tune) | er (reservoir buffer, 2000 examples, replay batch 32).
Cosine schedule per task, stepped per epoch (as E7/E13).

Logged per run (JSON):
  accuracy_matrix (headline setting), task_il_accuracy_matrix, class_il_accuracy_matrix, final_avg_acc,
  final_avg_acc_val (held-out 10% of train: use it, not test, to choose lr), old_head_norm_ratio (end of run / end of
  own task), row_norm_at_task_start (each task's rows when its task starts / at initialisation: pre-erasure),
  restored_head_acc (task-IL accuracy of the final features with every task's rows put back to their end-of-task
  values), probe_at_task_end and probe_acc_final (per-task linear probe on the head's input features; task-IL),
  recency_share (class-IL: fraction of test predictions on the newest task's classes).
With these, forgetting decomposes as in Eq. (2) of the paper: head erasure = restored - end head,
misfit = probe_final - restored, feature loss = probe_at_task_end - probe_final.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import base_parser, dataset_for, finish_args  # noqa: E402
from common.data import load_dataset, to_input  # noqa: E402
from common.models import TimmViT  # noqa: E402
from common.scores import linear_probe  # noqa: E402
from common.utils import already_done, result_path, save_json, set_seed  # noqa: E402
from experiments.e7_split_cifar100 import make_task_optimizer  # noqa: E402

DEFAULT_ADAM_LR = {"finetune": 1e-4, "frozen": 1e-3}
DEFAULT_EPOCHS = {"finetune": 3, "frozen": 10}


# --------------------------------------------------------------------------- data containers
class Split:
    """X: uint8 images [N,3,32,32] (finetune) or float features [N,D] (frozen); y: labels within the task."""

    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return self.y.numel()

    def subset(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(self), generator=g)[:n].to(self.y.device)
        return Split(self.X[idx], self.y[idx])


class Reservoir:
    """Reservoir buffer over examples (images or features), with labels and task ids (same rule as E7)."""

    def __init__(self, capacity, seed):
        self.cap, self.n_seen, self.rng = capacity, 0, np.random.default_rng(seed)
        self.X = self.y = self.t = None

    def add(self, X, y, t):
        if self.X is None:
            self.X = torch.empty((self.cap,) + tuple(X.shape[1:]), dtype=X.dtype, device=X.device)
            self.y = torch.empty(self.cap, dtype=torch.long, device=X.device)
            self.t = torch.empty(self.cap, dtype=torch.long, device=X.device)
        for i in range(len(y)):
            j = self.n_seen if self.n_seen < self.cap else int(self.rng.integers(0, self.n_seen + 1))
            if j < self.cap:
                self.X[j], self.y[j], self.t[j] = X[i], y[i], t
            self.n_seen += 1

    def sample(self, n, gen):
        idx = torch.randint(0, min(self.n_seen, self.cap), (n,), generator=gen).to(self.X.device)
        return self.X[idx], self.y[idx], self.t[idx]


# --------------------------------------------------------------------------- backends
class FinetuneBackend:
    """Full fine-tuning. head = model.head; feats() = the head's input (final-norm CLS token)."""

    def __init__(self, args, n_out, norm, device, smoke):
        if smoke:  # tiny random ViT at 32 px: runs on CPU without downloads
            self.model = TimmViT(n_out, model_name="vit_tiny_patch16_224", pretrained=False, img_size=32,
                                 patch_size=8).to(device)
            self.resize = None
        else:
            self.model = TimmViT(n_out, model_name=args.model_name, pretrained=True).to(device)
            self.resize = 224
        self.norm, self.device = norm, device
        self.amp = device.type == "cuda"
        self.clip = 1.0
        self.feat_layer = self.model.LAYERS[-1]
        self.eval_batch = 256 if self.resize else 512

    @property
    def head(self):
        return self.model.head

    def params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def train_mode(self, flag):
        self.model.train(flag)

    def logits(self, X, gen, augment):
        x = to_input(X, self.norm, gen, augment=augment, resize=self.resize)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            out = self.model.vit(x)
        return out.float()

    @torch.no_grad()
    def feats(self, X):
        was = self.model.training
        self.model.eval()
        out = []
        for i in range(0, X.shape[0], self.eval_batch):
            x = to_input(X[i:i + self.eval_batch], self.norm, None, augment=False, resize=self.resize)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                _, f = self.model.forward_features(x)
            out.append(f[self.feat_layer].float())
        self.model.train(was)
        return torch.cat(out)


class FrozenBackend:
    """Linear head on cached features; the backbone never changes."""

    def __init__(self, dim, n_out, device):
        self.lin = nn.Linear(dim, n_out).to(device)
        nn.init.trunc_normal_(self.lin.weight, std=0.02)   # timm's init for a ViT head
        nn.init.zeros_(self.lin.bias)
        self.clip = None

    @property
    def head(self):
        return self.lin

    def params(self):
        return list(self.lin.parameters())

    def train_mode(self, flag):
        self.lin.train(flag)

    def logits(self, X, gen, augment):
        return self.lin(X)

    @torch.no_grad()
    def feats(self, X):
        return X


@torch.no_grad()
def cached_features(args, ds_name, smoke, device):
    """CLS features (head input) of the pretrained ViT for CIFAR-100 train and test, un-augmented, cached on disk.
    Returns (train_feats, train_y, test_feats, test_y) on `device`."""
    tag = "smoke" if smoke else args.model_name
    cache = os.path.join(args.out, "e14_cache", f"{tag}__{ds_name}.pt")
    if os.path.exists(cache):
        d = torch.load(cache, map_location="cpu")
        return tuple(v.to(device) for v in (d["tr_f"], d["tr_y"], d["te_f"], d["te_y"]))
    tr = load_dataset(ds_name, args.data_root, True, device)
    te = load_dataset(ds_name, args.data_root, False, device)
    bk = FinetuneBackend(args, 100, tr.norm, device, smoke)
    t0 = time.perf_counter()
    tr_f, te_f = bk.feats(tr.x), bk.feats(te.x)
    print(f"[e14|frozen] features {tuple(tr_f.shape)} + {tuple(te_f.shape)} in {time.perf_counter() - t0:.0f}s",
          flush=True)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save({"tr_f": tr_f.cpu(), "tr_y": tr.y.cpu(), "te_f": te_f.cpu(), "te_y": te.y.cpu(),
                "model_name": tag}, cache + ".tmp")
    os.replace(cache + ".tmp", cache)
    del bk
    return tr_f, tr.y, te_f, te.y


def build_tasks(X_tr, y_tr, X_te, y_te, n_tasks, cpt):
    """Per task: train (90%), val (10%, fixed seed, never trained on), test. Labels remapped to 0..cpt-1."""
    tasks = []
    for t in range(n_tasks):
        cls = list(range(t * cpt, (t + 1) * cpt))
        parts = []
        for X, y in ((X_tr, y_tr), (X_te, y_te)):
            lut = torch.full((int(y.max()) + 1,), -1, dtype=torch.long, device=y.device)
            for new, old in enumerate(cls):
                lut[old] = new
            ny = lut[y]
            keep = (ny >= 0).nonzero(as_tuple=True)[0]
            parts.append((X[keep], ny[keep]))
        (Xa, ya), (Xt, yt) = parts
        # same stratified 10% hold-out rule as common.data.split_train_val, applied by index (works for features)
        tr_idx, va_idx = _stratified_indices(ya, 0.1)
        tasks.append({"train": Split(Xa[tr_idx], ya[tr_idx]), "val": Split(Xa[va_idx], ya[va_idx]),
                      "test": Split(Xt, yt)})
    return tasks


def _stratified_indices(y, frac, seed=12345):
    """Same rule as common.data.split_train_val (fixed seed, per class), returning index tensors."""
    g = torch.Generator().manual_seed(seed)
    yc = y.cpu()
    tr, va = [], []
    for c in torch.unique(yc).tolist():
        idx = (yc == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        k = int(round(frac * idx.numel()))
        va.append(idx[:k])
        tr.append(idx[k:])
    return torch.cat(tr).to(y.device), torch.cat(va).to(y.device)


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_from_feats(feats_list, ys, W, b, upto, cpt):
    """Task-IL and class-IL accuracy for tasks 0..upto from precomputed head-input features."""
    til, cil, newest = [], [], 0
    n_all = 0
    for j in range(upto + 1):
        lo = feats_list[j] @ W.T + b
        y = ys[j]
        til.append(float((lo[:, j * cpt:(j + 1) * cpt].argmax(1) == y).float().mean()))
        pc = lo[:, :(upto + 1) * cpt].argmax(1)
        cil.append(float((pc == y + j * cpt).float().mean()))
        newest += int((pc >= upto * cpt).sum())
        n_all += y.numel()
    return til, cil, newest / max(n_all, 1)


def task_rows(head, t, cpt):
    return head.weight[t * cpt:(t + 1) * cpt], head.bias[t * cpt:(t + 1) * cpt]


def rows_norm(head, t, cpt):
    W, b = task_rows(head, t, cpt)
    return float(torch.cat([W.flatten(), b]).norm())


_FROZEN_PROBES = {}


def probe_acc(bk, split_fit, split_test, seed, cache_key=None):
    """Linear probe fit on split_fit, scored on split_test. With a frozen backbone the features never change, so the
    result depends only on (task, fit subset, seed) and is computed once per process (cache_key)."""
    if cache_key is not None and cache_key in _FROZEN_PROBES:
        return _FROZEN_PROBES[cache_key]
    fa, fb = bk.feats(split_fit.X), bk.feats(split_test.X)
    acc = linear_probe(fa.cpu(), split_fit.y.cpu(), fb.cpu(), split_test.y.cpu(), seed=seed)[0]
    if cache_key is not None:
        _FROZEN_PROBES[cache_key] = acc
    return acc


# --------------------------------------------------------------------------- one run
def run(bk, tasks, args, seed, spec, head_mode, strategy, setting, device):
    cpt, n_tasks = args.cpt, len(tasks)
    head = bk.head
    with torch.no_grad():
        init_norms = [rows_norm(head, t, cpt) for t in range(n_tasks)]
    buf = Reservoir(args.replay_size, seed) if strategy == "er" else None
    gen = torch.Generator().manual_seed(seed * 7 + 3)
    opt, sched = None, None
    end_rows, end_norm, start_norm = {}, {}, []
    til_m, cil_m, probe_end, times = [], [], [], []
    test_feats = [None] * n_tasks
    adam_lr = args.adam_lr
    for t in range(n_tasks):
        ts = time.perf_counter()
        sl = (t * cpt, (t + 1) * cpt)
        with torch.no_grad():
            start_norm.append(rows_norm(head, t, cpt) / max(init_norms[t], 1e-12))
            if head_mode == "shared_reinit":
                W, b = task_rows(head, t, cpt)
                nn.init.trunc_normal_(W, std=0.02)
                b.zero_()
        if opt is None or args.opt_state == "reset":
            groups = [{"params": bk.params(), "lr": args.lr}]
            opt, _ = make_task_optimizer(spec, groups, args.lr, adam_lr)
        else:
            for g_ in opt.param_groups:
                g_["lr"] = g_["initial_lr"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        tr = tasks[t]["train"]
        lg = torch.Generator().manual_seed(seed * 1000 + t)
        n_b = len(tr) // args.batch
        for ep in range(args.epochs):
            bk.train_mode(True)
            order = torch.randperm(len(tr), generator=lg).to(tr.y.device)
            for k in range(n_b):
                idx = order[k * args.batch:(k + 1) * args.batch]
                opt.zero_grad(set_to_none=True)
                out = bk.logits(tr.X[idx], lg, augment=True)
                y = tr.y[idx]
                if setting == "class":
                    loss = F.cross_entropy(out[:, :sl[1]], y + sl[0])
                else:
                    loss = F.cross_entropy(out[:, sl[0]:sl[1]], y)
                if buf is not None and buf.n_seen > 0:
                    xr, yr, trr = buf.sample(args.replay_batch, gen)
                    o = bk.logits(xr, gen, augment=True)
                    if setting == "class":
                        loss = loss + F.cross_entropy(o[:, :sl[1]], yr + trr * cpt)
                    else:
                        o = o.view(o.shape[0], -1, cpt)[torch.arange(o.shape[0], device=o.device), trr]
                        loss = loss + F.cross_entropy(o, yr)
                loss.backward()
                if bk.clip:
                    nn.utils.clip_grad_norm_(bk.params(), bk.clip)
                opt.step()
            sched.step()
        bk.train_mode(False)
        with torch.no_grad():
            W, b = task_rows(head, t, cpt)
            end_rows[t] = (W.detach().clone(), b.detach().clone())
            end_norm[t] = rows_norm(head, t, cpt)
        if buf is not None:
            buf.add(tr.X, tr.y, t)
        frozen_key = (id(tasks), t, seed, args.probe_n) if isinstance(bk, FrozenBackend) else None
        fit = tr.subset(args.probe_n, seed * 100 + t)
        probe_end.append(probe_acc(bk, fit, tasks[t]["test"], seed, frozen_key))
        # features of every seen test set at the current weights (frozen mode: unchanged)
        for j in range(t + 1):
            if test_feats[j] is None or args.mode == "finetune":
                test_feats[j] = bk.feats(tasks[j]["test"].X)
        til, cil, rec = eval_from_feats(test_feats[:t + 1], [tasks[j]["test"].y for j in range(t + 1)],
                                        head.weight.detach().float(), head.bias.detach().float(), t, cpt)
        til_m.append(til)
        cil_m.append(cil)
        times.append(time.perf_counter() - ts)
        print(f"[e14|{args.mode}|{strategy}|{spec}|{head_mode}|{setting}|s{seed}] T{t + 1:2d} "
              f"til={np.mean(til):.3f} cil={np.mean(cil):.3f} probe_end={probe_end[-1]:.3f} "
              f"start-norm={start_norm[-1]:.3f} ({times[-1]:.0f}s)", flush=True)
    T = n_tasks - 1
    Wf, bf = head.weight.detach().float().clone(), head.bias.detach().float().clone()
    ys = [tasks[j]["test"].y for j in range(n_tasks)]
    _, _, recency = eval_from_feats(test_feats, ys, Wf, bf, T, cpt)
    Wr, br = Wf.clone(), bf.clone()
    for j in range(n_tasks):
        Wr[j * cpt:(j + 1) * cpt], br[j * cpt:(j + 1) * cpt] = end_rows[j][0].float(), end_rows[j][1].float()
    restored, _, _ = eval_from_feats(test_feats, ys, Wr, br, T, cpt)
    probe_final = [probe_acc(bk, tasks[j]["train"].subset(args.probe_n, seed * 100 + j), tasks[j]["test"], seed,
                             (id(tasks), j, seed, args.probe_n) if isinstance(bk, FrozenBackend) else None)
                   for j in range(n_tasks)]
    vf = [bk.feats(tasks[j]["val"].X) for j in range(n_tasks)]
    v_til, v_cil, _ = eval_from_feats(vf, [tasks[j]["val"].y for j in range(n_tasks)], Wf, bf, T, cpt)
    with torch.no_grad():
        ratios = [rows_norm(head, j, cpt) / max(end_norm[j], 1e-12) for j in range(n_tasks)]
    acc = cil_m if setting == "class" else til_m
    final = acc[-1]
    forget_first = [acc[j][j] - final[j] for j in range(T)]
    return {"accuracy_matrix": acc, "task_il_accuracy_matrix": til_m, "class_il_accuracy_matrix": cil_m,
            "final_avg_acc": float(np.mean(final)),
            "final_avg_acc_val": float(np.mean(v_cil if setting == "class" else v_til)),
            "task_il_final_avg": float(np.mean(til_m[-1])), "class_il_final_avg": float(np.mean(cil_m[-1])),
            "mean_forgetting_first": float(np.mean(forget_first)) if forget_first else None,
            "old_head_norm_ratio": ratios, "row_norm_at_task_start": start_norm,
            "restored_head_acc": restored, "final_avg_restored": float(np.mean(restored)),
            "probe_at_task_end": probe_end, "probe_acc_final": probe_final,
            "final_avg_probe": float(np.mean(probe_final)), "final_avg_probe_end": float(np.mean(probe_end)),
            "recency_share": recency, "time_per_task_s": times, "opt_spec": spec, "head": head_mode,
            "setting": setting}


def main():
    ap = base_parser(__doc__)
    ap.set_defaults(seeds=[0, 1, 2, 3, 4], batch=None)
    ap.add_argument("--mode", default="finetune", choices=["finetune", "frozen"])
    ap.add_argument("--model_name", default="vit_small_patch16_224")
    ap.add_argument("--strategies", nargs="+", default=["uniform", "er"], choices=["uniform", "er"])
    ap.add_argument("--opts", nargs="+", default=["adam:0", "adam_l2:1e-4", "adamw:0.05"])
    ap.add_argument("--heads", nargs="+", default=["shared"], choices=["shared", "shared_reinit"])
    ap.add_argument("--setting", default="task", choices=["task", "class"])
    ap.add_argument("--opt_state", default="reset", choices=["reset", "keep"])
    ap.add_argument("--cpt", type=int, default=10)
    ap.add_argument("--n_tasks", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None, help="per task; default 3 (finetune) / 10 (frozen)")
    ap.add_argument("--adam_lr", type=float, default=None, help="default 1e-4 (finetune) / 1e-3 (frozen)")
    ap.add_argument("--lr", type=float, default=None, help="SGD lr; default 0.01 (finetune) / 0.05 (frozen)")
    ap.add_argument("--replay_size", type=int, default=2000)
    ap.add_argument("--replay_batch", type=int, default=32)
    ap.add_argument("--probe_n", type=int, default=2500)
    args = finish_args(ap.parse_args())
    mode = args.mode
    args.epochs = args.epochs or DEFAULT_EPOCHS[mode]
    args.adam_lr = args.adam_lr or DEFAULT_ADAM_LR[mode]
    args.lr = args.lr or (0.01 if mode == "finetune" else 0.05)
    args.batch = args.batch or (64 if mode == "finetune" else 128)
    args.n_tasks = args.n_tasks or 100 // args.cpt
    if args.smoke:
        args.epochs, args.n_tasks, args.batch, args.probe_n = 1, min(3, args.n_tasks), 32, 200
        args.replay_size = 100
    ds = dataset_for("cifar100", args.smoke)
    if mode == "frozen":
        X_tr, y_tr, X_te, y_te = cached_features(args, ds, args.smoke, args.device)
    else:
        tr = load_dataset(ds, args.data_root, True, args.device)
        te = load_dataset(ds, args.data_root, False, args.device)
        X_tr, y_tr, X_te, y_te, norm = tr.x, tr.y, te.x, te.y, tr.norm
    tasks = build_tasks(X_tr, y_tr, X_te, y_te, args.n_tasks, args.cpt)
    n_out = args.n_tasks * args.cpt

    bname = f"{mode}-cifar100-{args.n_tasks}t"
    if args.setting == "class":
        bname += "-cil"
    if args.opt_state == "keep":
        bname += "-keep"
    if args.epochs != DEFAULT_EPOCHS[mode]:
        bname += f"-ep{args.epochs}"
    for strategy in args.strategies:
        for spec in args.opts:
            lr_tag = "" if spec.startswith("sgd:") or abs(args.adam_lr - DEFAULT_ADAM_LR[mode]) < 1e-12 \
                else f"-alr{args.adam_lr:g}"
            for head in args.heads:
                for seed in args.seeds:
                    path = result_path(args.out, "e14_vit_cl", bname + lr_tag, strategy, spec.replace(":", "_wd"),
                                       head, f"s{seed}")
                    if already_done(path, args.overwrite):
                        continue
                    set_seed(seed)
                    if mode == "frozen":
                        bk = FrozenBackend(X_tr.shape[1], n_out, args.device)
                    else:
                        bk = FinetuneBackend(args, n_out, norm, args.device, args.smoke)
                    t0 = time.perf_counter()
                    r = run(bk, tasks, args, seed, spec, head, strategy, args.setting, args.device)
                    save_json({"experiment": "e14_vit_cl", "mode": mode, "benchmark": bname + lr_tag,
                               "model_name": "smoke" if args.smoke else args.model_name, "strategy": strategy,
                               "seed": seed, "classes_per_task": args.cpt, "n_tasks": args.n_tasks,
                               "epochs_per_task": args.epochs, "batch": args.batch,
                               "adam_lr": None if spec.startswith("sgd:") else args.adam_lr,
                               "sgd_lr": args.lr if spec.startswith("sgd:") else None,
                               "opt_state": args.opt_state, "torch_version": torch.__version__,
                               "deterministic": bool(args.deterministic), "total_time_s": time.perf_counter() - t0,
                               **r}, path)
                    print(f"[e14|{bname + lr_tag}|{strategy}|{spec}|{head}|s{seed}] final {r['final_avg_acc']:.3f} "
                          f"restored {r['final_avg_restored']:.3f} probe {r['final_avg_probe']:.3f}", flush=True)
                    del bk
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
