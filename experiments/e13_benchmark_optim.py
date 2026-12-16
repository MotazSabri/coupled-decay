"""E13 - Does the optimiser's weight-decay form change a standard continual-learning benchmark?

20-task Split-CIFAR-100, ResNet-18, task-incremental, 10 epochs per task (the E7 protocol), with the
optimiser and head layout varied:
  --opts    name:wd specs. sgd:1e-4 (E7 default) | adam:0 | adam_l2:<wd> | adam_l2_masked:<wd> |
            adam_l2_silent_only:<wd> | adamw:<wd>. Adam-family lr = --adam_lr (1e-3, as in E10/E12).
  --heads   shared (one 100-way Linear, logits sliced per task: old rows get ZERO gradients, so coupled
            Adam erases them, cf. E10) | separate (one head per task, old heads out of the graph).
Per run: final task-IL accuracy with the trained heads, final per-task linear-probe accuracy on the
layer4 features (head refit), forgetting, BWT, old-head norm ratio (end of run / end of its own task).

Questions: (1) does coupled Adam forget more than SGD / plain Adam / strong AdamW on the benchmark, and
how much of it is the head (shared vs separate) vs the backbone (probe)? (2) does masking decay on
silent weights remove the backbone part? (3) does the ranking of strategies change between head accuracy
and probe accuracy?
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import base_parser, dataset_for, finish_args  # noqa: E402
from common.data import load_dataset, split_train_val  # noqa: E402
from common.utils import already_done, result_path, save_json  # noqa: E402
import experiments.e7_split_cifar100 as e7  # noqa: E402
from experiments.e7_split_cifar100 import run  # noqa: E402


def main():
    ap = base_parser(__doc__)
    ap.set_defaults(seeds=[0, 1, 2])
    ap.add_argument("--strategies", nargs="+", default=["uniform", "er"],
                    choices=["uniform", "er", "ewc", "lwf", "der"])
    ap.add_argument("--dataset", default="cifar100", choices=["cifar100", "cifar10"])
    ap.add_argument("--cpt", type=int, default=None, help="classes per task (default 5 for CIFAR-100, 2 for CIFAR-10)")
    ap.add_argument("--lwf_alpha", type=float, default=1.0)
    ap.add_argument("--der_alpha", type=float, default=0.5)
    ap.add_argument("--ewc_lambda", type=float, default=100.0)
    ap.add_argument("--opts", nargs="+",
                    default=["sgd:1e-4", "adam:0", "adam_l2:1e-4", "adam_l2:5e-4", "adam_l2_masked:5e-4",
                             "adamw:0.05"])
    ap.add_argument("--heads", nargs="+", default=["shared", "separate"],
                    choices=["shared", "separate", "shared_reinit"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.05, help="SGD lr (E7)")
    ap.add_argument("--adam_lr", type=float, default=1e-3)
    ap.add_argument("--aps_beta", type=float, default=0.5)
    ap.add_argument("--replay_size", type=int, default=2000)
    ap.add_argument("--replay_batch", type=int, default=32)
    ap.add_argument("--n_tasks", type=int, default=None, help="default: all classes (20 for CIFAR-100, 5 for CIFAR-10)")
    ap.add_argument("--setting", default="task", choices=["task", "class"],
                    help="task- or class-incremental (class: uniform / er / der, shared or shared_reinit head)")
    ap.add_argument("--opt_state", default="reset", choices=["reset", "keep"],
                    help="reset: new optimiser per task (default, all earlier runs); keep: one optimiser for the run, "
                         "Adam's moment estimates carried across task boundaries")
    args = finish_args(ap.parse_args())
    if args.setting == "class":
        bad = [s for s in args.strategies if s not in ("uniform", "er", "der")] + \
              [h for h in args.heads if h == "separate"]
        if bad:
            ap.error(f"--setting class does not support {bad}")
    n_cls = 100 if args.dataset == "cifar100" else 10
    cpt = args.cpt or (5 if args.dataset == "cifar100" else 2)
    e7.CPT = cpt                       # run() and its helpers read the module-level CPT
    args.n_tasks = args.n_tasks or n_cls // cpt
    if args.smoke:
        args.epochs, args.n_tasks, args.batch = 1, min(3, args.n_tasks), 32
    ds = dataset_for(args.dataset, args.smoke)
    tr = load_dataset(ds, args.data_root, True, args.device)
    te = load_dataset(ds, args.data_root, False, args.device)
    tasks_tr, tasks_val, tests = [], [], []
    for t in range(args.n_tasks):
        cls = list(range(t * cpt, (t + 1) * cpt))
        a, v = split_train_val(tr.classes_subset(cls), 0.1)
        tasks_tr.append(a)
        tasks_val.append(v)
        tests.append(te.classes_subset(cls))
    for strategy in args.strategies:
        lam = args.ewc_lambda if strategy == "ewc" else None
        sname = strategy if lam is None else f"ewc_l{lam:g}"
        for spec in args.opts:
            for head in args.heads:
                for seed in args.seeds:
                    # benchmark tag: dataset, number of tasks, classes per task when not the dataset default,
                    # '-cil' for class-incremental, and '-alr<lr>' when the Adam-family lr is not the default 1e-3
                    # (SGD runs ignore --adam_lr and are not tagged). The original 20-task CIFAR-100 files keep
                    # their untagged names.
                    default_cpt = 5 if args.dataset == "cifar100" else 2
                    bname = f"{args.dataset}-{args.n_tasks}t" + ("" if cpt == default_cpt else f"-{cpt}c")
                    if args.setting == "class":
                        bname += "-cil"
                    if args.opt_state == "keep":
                        bname += "-keep"
                    if not spec.startswith("sgd:") and abs(args.adam_lr - 1e-3) > 1e-12:
                        bname += f"-alr{args.adam_lr:g}"
                    bench = "" if bname == "cifar100-20t" else bname
                    parts = ([bench] if bench else []) + [sname, spec.replace(":", "_wd"), head, f"s{seed}"]
                    path = result_path(args.out, "e13_benchmark_optim", *parts)
                    if already_done(path, args.overwrite):
                        continue
                    r = run(strategy, lam, tasks_tr, tasks_val, tests, tr.norm, args, seed, args.device,
                            opt_spec=spec, head=head, probe=True, setting=args.setting)
                    save_json({"experiment": "e13_benchmark_optim", "strategy": sname, "seed": seed,
                               "benchmark": bname, "classes_per_task": cpt,
                               "adam_lr": None if spec.startswith("sgd:") else args.adam_lr,
                               "opt_state": args.opt_state,
                               "torch_version": torch.__version__, "cudnn_version": torch.backends.cudnn.version(),
                               "deterministic": bool(args.deterministic),
                               "epochs_per_task": args.epochs, "n_tasks": args.n_tasks, **r}, path)
                    print(f"[e13|{sname}|{spec}|{head}|s{seed}] final head acc {r['final_avg_acc']:.3f} "
                          f"probe {r['final_avg_probe']:.3f} old-head norm "
                          f"{sum(r['old_head_norm_ratio'][:-1]) / max(len(r['old_head_norm_ratio']) - 1, 1):.3f}",
                          flush=True)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
