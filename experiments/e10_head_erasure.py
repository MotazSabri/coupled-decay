"""E10 - Head erasure: when does "retention" measure the old head decaying rather than forgetting?

Hypothesis. In task-incremental training the old task's output rows get no task gradient in
Phase 2. Whether weight decay still shrinks them depends on three things:
  * head layout   shared Linear whose logits are sliced per task (rows get a ZERO gradient every
                  step) vs separate per-task heads (the old head is not in the graph at all);
  * zero_grad     set_to_none=True (PyTorch >= 2.0 default: .grad is None, optimisers SKIP the
                  parameter) vs False (pre-2.0 default: .grad is a zero tensor, decay applies);
  * optimiser     Adam with coupled L2 normalises the decay term, so a zero-gradient row moves by
                  ~lr per step regardless of its size (fast erasure); AdamW / SGD shrink it by a
                  factor (1 - lr*wd) per step (slow).
Prediction: erasure only when the old head still receives a (zero) gradient, i.e. shared head, or
separate heads with set_to_none=False; and it is fast only for Adam + coupled L2.

Per seed, Phase 1 is trained once (shared head); every Phase-2 variant starts from those weights.
For each variant we log, per epoch, the old-head norm ratio and three retention measures:
  retention_end_head       Phase-1 accuracy with the head as it is after Phase 2 (what papers report)
  retention_restored_head  same features, old head rows restored from the end of Phase 1
                           (removes head decay; what is left is feature forgetting + misfit)
  retention_probe_refit    linear probe refit on Phase-1 training features after Phase 2
"""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import TwoPhaseData, base_parser, finish_args  # noqa: E402
from common.models import SplitHead, to_separate_heads  # noqa: E402
from common.runners import auto_lr, auto_optimizer, model_kwargs, run_phase1  # noqa: E402
from common.scores import extract, linear_probe  # noqa: E402
from common.train import evaluate, layer_groups, make_optimizer, train_phase  # noqa: E402
from common.utils import already_done, load_json, result_path, save_json  # noqa: E402

CONFIGS = {
    "layered_av": ("layered", "cifar10", "animals_to_vehicles"),
    "hybrid_hh": ("hybrid", "cifar10", "half_to_half"),
    "resnet18_c100_50": ("resnet18", "cifar100", "c100_50"),
}


def old_rows(model, n_p1):
    c = model.classifier
    if isinstance(c, SplitHead):
        return c.heads[0].weight, c.heads[0].bias
    return c.weight[:n_p1], c.bias[:n_p1]


@torch.no_grad()
def restored_head_retention(model, S1_head, data, sl1):
    """Phase-1 accuracy of the current features with the old head rows put back to their
    end-of-Phase-1 values (computed on a copy; the model is untouched)."""
    m = copy.deepcopy(model)
    W, b = old_rows(m, data.n_p1)
    W.copy_(S1_head[0])
    b.copy_(S1_head[1])
    return evaluate(m, data.eval_loader(data.p1_test), sl1)


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--configs", nargs="+", default=["layered_av", "hybrid_hh"], choices=list(CONFIGS))
    ap.add_argument("--p1_optimizer", default="auto")
    ap.add_argument("--optimizers", nargs="+", default=["adam_l2", "adamw", "sgd"])
    ap.add_argument("--wds", type=float, nargs="+", default=[0.0, 1e-4, 5e-4])
    ap.add_argument("--heads", nargs="+", default=["shared", "separate_none", "separate_zeros"],
                    help="shared | separate_none (set_to_none=True) | separate_zeros (set_to_none=False)")
    ap.add_argument("--epochs_p1", type=int, default=25)
    ap.add_argument("--epochs_p2", type=int, default=20)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--p1_probe_only", action="store_true",
                    help="patch existing result files: retrain Phase 1 only, add p1_probe (+ p1_acc_recheck)")
    args = finish_args(ap.parse_args())
    e1, e2 = (2, 2) if args.smoke else (args.epochs_p1, args.epochs_p2)
    batch = 32 if args.smoke else args.batch

    for cfg in args.configs:
        arch, dataset, task = CONFIGS[cfg]
        data = TwoPhaseData(dataset, task, args.data_root, args.device, args.smoke)
        sl1, sl2 = (0, data.n_p1), (data.n_p1, data.n_p1 + data.n_p2)
        p1_opt = auto_optimizer(arch, args.p1_optimizer)
        clip = args.clip if args.clip is not None else (1.0 if arch == "resnet18" else None)
        for seed in args.seeds:
            path = result_path(args.out, "e10_head_erasure", cfg, f"p1{p1_opt}", f"s{seed}")
            if args.p1_probe_only:
                if not os.path.exists(path):
                    print(f"[e10] no result file to patch: {path}", flush=True)
                    continue
                old_rec = load_json(path)
                if "p1_probe" in old_rec and not args.overwrite:
                    continue
            elif already_done(path, args.overwrite):
                continue
            tag = f"[e10|{cfg}|s{seed}]"
            model, hist, _, _ = run_phase1(arch, model_kwargs(arch), data, seed, p1_opt,
                                           auto_lr(arch, p1_opt, None), e1, batch, args.device, track=False,
                                           clip=clip, log_prefix=tag)
            S1 = copy.deepcopy(model.state_dict())
            W1, b1 = (t.detach().clone() for t in old_rows(model, data.n_p1))
            fit_ds = data.p1_train
            if len(fit_ds) > 10000:
                g = torch.Generator().manual_seed(seed)
                fit_ds = fit_ds.take(torch.randperm(len(fit_ds), generator=g)[:10000])
            # Baseline for the decomposition: a probe on the end-of-Phase-1 features, fitted exactly like the
            # Phase-2 probe below, so (p1_probe - probe after P2) isolates feature loss from probe-vs-head gaps.
            deep = model.LAYERS[-1]
            fa0 = extract(model, data.eval_loader(fit_ds), sl1, [deep])
            ia0 = extract(model, data.eval_loader(data.p1_test), sl1, [deep])
            p1_probe, _ = linear_probe(fa0["feats"][deep], fa0["y"], ia0["feats"][deep], ia0["y"], seed=seed)
            if args.p1_probe_only:
                old_rec["p1_probe"] = p1_probe
                old_rec["p1_acc_recheck"] = hist[-1]["acc"]
                save_json(old_rec, path)
                print(f"{tag} patched p1_probe={p1_probe:.3f} (P1 acc {hist[-1]['acc']:.3f}, "
                      f"file had {old_rec['p1_acc']:.3f})", flush=True)
                del model
                torch.cuda.empty_cache()
                continue
            rec = {"experiment": "e10_head_erasure", "config": cfg, "arch": arch, "seed": seed,
                   "p1_optimizer": p1_opt, "p1_acc": hist[-1]["acc"], "p1_probe": p1_probe, "variants": {}}
            for opt_name in args.optimizers:
                lr = auto_lr(arch, opt_name, None)
                for wd in args.wds:
                    for head in args.heads:
                        name = f"{opt_name}|wd{wd:g}|{head}"
                        m = copy.deepcopy(model)
                        m.load_state_dict(S1)
                        if head.startswith("separate"):
                            to_separate_heads(m, [data.n_p1, data.n_p2])
                            m.classifier.active = 1          # only the Phase-2 head is in the graph
                            if head == "separate_zeros":
                                # In a real run the old head was trained in Phase 1 on the same model object,
                                # so it still holds a .grad tensor; set_to_none=False keeps zeroing it to a
                                # zero tensor instead of None. Reproduce that state (the copy above dropped it).
                                for p in m.classifier.heads[0].parameters():
                                    p.grad = torch.zeros_like(p)
                        opt = make_optimizer(opt_name, layer_groups(m, lr), lr, wd)
                        # Adam/SGD keep per-parameter state; a .grad that was None from the first step
                        # means the old head never enters the optimiser state.
                        norms = []

                        def eval_fn(m=m):
                            W, _ = old_rows(m, data.n_p1)
                            norms.append(float(W.norm() / W1.norm()))
                            return {"p1_retention": evaluate(m, data.eval_loader(data.p1_test), sl1),
                                    "p2_acc": evaluate(m, data.eval_loader(data.p2_test), sl2),
                                    "old_head_norm_ratio": norms[-1]}
                        h2 = train_phase(m, data.train_loader(2, batch, seed * 1000 + 2), opt, e2, sl2,
                                         clip=clip, eval_fn=eval_fn, log_prefix=tag + f"[{name}]",
                                         zero_grad_none=(head != "separate_zeros"))
                        if isinstance(m.classifier, SplitHead):
                            m.classifier.active = None
                        deep = m.LAYERS[-1]
                        fa = extract(m, data.eval_loader(fit_ds), sl1, [deep])
                        ia = extract(m, data.eval_loader(data.p1_test), sl1, [deep])
                        refit, _ = linear_probe(fa["feats"][deep], fa["y"], ia["feats"][deep], ia["y"], seed=seed)
                        r = {"optimizer": opt_name, "lr": lr, "wd": wd, "head": head,
                             "retention_end_head": h2[-1]["p1_retention"],
                             "retention_restored_head": restored_head_retention(m, (W1, b1), data, sl1),
                             "retention_probe_refit": refit,
                             "p2_acc": h2[-1]["p2_acc"],
                             "old_head_norm_ratio": h2[-1]["old_head_norm_ratio"],
                             "old_head_norm_curve": [h["old_head_norm_ratio"] for h in h2],
                             "retention_curve": [h["p1_retention"] for h in h2]}
                        rec["variants"][name] = r
                        print(f"{tag}[{name}] head-norm x{r['old_head_norm_ratio']:.3f} "
                              f"ret end={r['retention_end_head']:.3f} restored={r['retention_restored_head']:.3f} "
                              f"probe={r['retention_probe_refit']:.3f} p2={r['p2_acc']:.3f}", flush=True)
                        del m
            save_json(rec, path)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
