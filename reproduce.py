"""Rerun the experiments of the paper. Resumable: a run whose result file exists is skipped.

  python reproduce.py --list                      # show every job and its command, run nothing
  python reproduce.py --only benchmark --gpu 0    # one group (see GROUPS below, or the README table)
  python reproduce.py --all --gpu 0               # everything except CGLB (several GPU-days)
  python reproduce.py --smoke                     # a few minutes on CPU: every job runs end to end on tiny data
  python reproduce.py --only benchmark --seeds 0  # override every selected job's seeds

Results go to results/ by default (--out to change it); each experiment writes one JSON file per run into
results/<experiment>/. To regenerate the paper's numbers from them:  python -m analysis.make_paper_nc
CGLB runs in its own environment: see tools/cglb/run_cglb_v2.sh and the README.

The jobs below produce every cell the paper reports, with the seeds it reports. Every result file records the
software environment it was produced in (key "env"; see common/utils.py).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def seeds(a, b):
    return [str(s) for s in range(a, b + 1)]


ALL_OPTS = ["sgd:1e-4", "adam:0", "adam_l2:1e-4", "adam_l2:5e-4", "adamw:0.05"]
E13 = "experiments.e13_benchmark_optim"
E14 = "experiments.e14_vit_cl"
E12 = "experiments.e12_silent_erasure"
DET = ["--deterministic"]

# group: [(job name, module, arguments, seeds)]. Groups follow the paper's sections; the README maps tables to jobs.
GROUPS = {
    # Section 4, Table 1, Figure 1
    "benchmark": [
        ("main_table", E13, [*DET], seeds(0, 4)),
        ("methods", E13, ["--strategies", "ewc", "lwf", "der", "--opts", *ALL_OPTS, "--heads", "shared", *DET],
         seeds(0, 4)),
        ("headline_er_lwf", E13, ["--strategies", "er", "lwf", "--opts", "adam:0", "adam_l2:1e-4", "adamw:0.05",
                                  "--heads", "shared", *DET], seeds(0, 9)),
        ("decay_sweep", E13, ["--strategies", "er", "lwf", "--opts", "adam_l2:1e-5", "adam_l2:3e-5", "adam_l2:1e-3",
                              "adamw:1e-4", "adamw:1e-3", "adamw:1e-2", "adamw:0.1", "--heads", "shared", *DET],
         seeds(0, 4)),
    ],
    # Section 4.2, Supplementary Table (learning-rate sweep)
    "learning_rate": [
        (f"lr_{lr}", E13, ["--adam_lr", lr, "--strategies", "uniform", "er", "lwf", "--opts", "adam_l2:1e-4",
                           "adamw:0.05", "--heads", "shared", *DET], seeds(0, 4))
        for lr in ("1e-4", "3e-4", "3e-3", "1e-2")
    ],
    # Section 4.3, Supplementary Table (sequence length) and Split CIFAR-10
    "length": [
        (f"length_{n}t", E13, ["--n_tasks", n, "--strategies", "uniform", "er", "ewc", "lwf", "der", "--opts",
                               *ALL_OPTS, "--heads", "shared", *DET], seeds(0, 4))
        for n in ("5", "10")
    ] + [
        ("cifar10", E13, ["--dataset", "cifar10", "--strategies", "uniform", "er", "ewc", "lwf", "der", "--opts",
                          *ALL_OPTS, "--heads", "shared", *DET], seeds(0, 2)),
    ],
    # Section 4.4, Table 2, Supplementary Table (recency bias)
    "class_incremental": [
        ("cil_er", E13, ["--setting", "class", "--n_tasks", "10", "--strategies", "er", "--opts", *ALL_OPTS,
                         "--heads", "shared", "shared_reinit", *DET], seeds(0, 9)),
        ("cil_der", E13, ["--setting", "class", "--n_tasks", "10", "--strategies", "der", "--opts", *ALL_OPTS,
                          "--heads", "shared", "shared_reinit", *DET], seeds(0, 2)),
    ],
    # Section 4.5, Supplementary Table S3 (EWC strength re-tuned per optimiser); lambda_EWC = 100 is in "benchmark"
    "ewc_strength": [
        (f"ewc_{lam}", E13, ["--strategies", "ewc", "--ewc_lambda", lam, "--opts", "adam:0", "adam_l2:1e-4",
                             "adamw:0.05", "--heads", "shared", *DET], seeds(0, 2))
        for lam in ("10", "30", "1000")
    ],
    # Section 5, Table 3, Supplementary Table (ViT sweeps)
    "vit": [
        ("vit_finetune", E14, ["--mode", "finetune", "--strategies", "uniform", "er", "--opts", "adam:0",
                               "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", *DET], seeds(0, 4)),
        ("vit_finetune_cil", E14, ["--mode", "finetune", "--setting", "class", "--strategies", "er", "--opts",
                                   "adam:0", "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", "shared_reinit", *DET],
         seeds(0, 2)),
        ("vit_finetune_keep", E14, ["--mode", "finetune", "--opt_state", "keep", "--strategies", "uniform", "er",
                                    "--opts", "adam:0", "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", *DET],
         seeds(0, 2)),
    ] + [
        (f"vit_finetune_lr_{lr}", E14, ["--mode", "finetune", "--adam_lr", lr, "--strategies", "uniform", "er",
                                        "--opts", "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", *DET],
         seeds(0, 2))
        for lr in ("3e-5", "3e-4")
    ] + [
        ("vit_frozen", E14, ["--mode", "frozen", "--strategies", "uniform", "er", "--opts", "adam:0", "adam_l2:1e-5",
                             "adam_l2:1e-4", "adam_l2:1e-3", "adamw:0.01", "adamw:0.05", "adamw:0.1", "sgd:1e-4",
                             "--heads", "shared", *DET], seeds(0, 9)),
        ("vit_frozen_reinit", E14, ["--mode", "frozen", "--strategies", "uniform", "er", "--opts", "adam:0",
                                    "adam_l2:1e-4", "adamw:0.05", "--heads", "shared_reinit", *DET], seeds(0, 9)),
        ("vit_frozen_cil", E14, ["--mode", "frozen", "--setting", "class", "--strategies", "uniform", "er", "--opts",
                                 "adam:0", "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", "shared_reinit", *DET],
         seeds(0, 9)),
        ("vit_frozen_keep", E14, ["--mode", "frozen", "--opt_state", "keep", "--strategies", "uniform", "er",
                                  "--opts", "adam:0", "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", *DET],
         seeds(0, 9)),
    ],
    # Section 6, Tables 4 and 5 (E10 and the pre-erasure control)
    "head_erasure": [
        ("e10_small_nets", "experiments.e10_head_erasure", ["--configs", "layered_av", "hybrid_hh", *DET], seeds(0, 4)),
        ("e10_resnet", "experiments.e10_head_erasure", ["--configs", "resnet18_c100_50", "--wds", "0", "1e-4",
                                                        "5e-4", *DET], seeds(0, 4)),
        ("reinit_control", E13, ["--strategies", "uniform", "lwf", "--opts", "adam:0", "adam_l2:1e-4", "adam_l2:5e-4",
                                 "--heads", "shared_reinit", "shared", "separate", *DET], seeds(0, 4)),
    ],
    # Section 6.2, Tables 6 and 7
    "optimiser_state": [
        ("keep_state", E13, ["--opt_state", "keep", "--strategies", "uniform", "er", "lwf", "--opts", "adam:0",
                             "adam_l2:1e-4", "adamw:0.05", "--heads", "shared", *DET], seeds(0, 9)),
        ("keep_state_reinit", E13, ["--opt_state", "keep", "--strategies", "uniform", "lwf", "--opts", "adam:0",
                                    "adam_l2:1e-4", "adamw:0.05", "--heads", "shared_reinit", *DET], seeds(0, 4)),
        ("e16_onset", "experiments.e16_kept_state_onset", ["--configs", "layered_av", "--lams", "1e-4", "5e-4", *DET],
         seeds(0, 4)),
    ],
    # Section 7, Supplementary Table (silent-weight test, E12)
    "backbone": [
        ("e12_layered", E12, ["--configs", "layered_av", *DET], seeds(0, 4)),
        ("e12_layered_same_opt", E12, ["--configs", "layered_av", "--p1_optimizer", "adam_l2", "--p1_wd", "1e-3",
                                       "--runs", "adam:0", "adam_l2:1e-3", "adam_l2_masked:1e-3",
                                       "adam_l2_silent_only:1e-3", "adamw:0.05", *DET], seeds(0, 4)),
        ("e12_layered_adamw", E12, ["--configs", "layered_av", "--extend", "--runs", "adamw:0.01", "adamw:0.05",
                                    "adamw:0.1", *DET], seeds(0, 4)),
        ("e12_resnet", E12, ["--configs", "resnet18_c100_50", *DET], seeds(0, 4)),
    ] + [
        (f"e12_resnet_same_opt_{wd}", E12, ["--configs", "resnet18_c100_50", "--p1_optimizer", "adam_l2", "--p1_wd",
                                            wd, "--runs", "adam:0", f"adam_l2:{wd}", f"adam_l2_masked:{wd}",
                                            f"adam_l2_silent_only:{wd}", "adamw:0.05", *DET], seeds(0, 4))
        for wd in ("5e-4", "1e-3")
    ] + [
        # must run after e12_resnet: it adds runs to the same files
        ("e12_resnet_extend", E12, ["--configs", "resnet18_c100_50", "--extend", "--runs", "adamw:0.01", "adamw:0.05",
                                    "adamw:0.1", "adam_l2:2e-4", "adam_l2_masked:2e-4", "adam_l2:3e-4",
                                    "adam_l2_masked:3e-4", *DET], seeds(0, 4)),
    ],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=None, help=f"groups or job names; groups: {', '.join(GROUPS)}")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seeds", nargs="+", default=None, help="override each job's seeds")
    ap.add_argument("--gpu", default=None, help="sets CUDA_VISIBLE_DEVICES")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run of every job into results_smoke/")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    jobs = [(g, *j) for g, js in GROUPS.items() for j in js]
    if args.only:
        jobs = [j for j in jobs if j[0] in args.only or j[1] in args.only]
    elif not (args.all or args.smoke or args.list):
        ap.error("choose --only <group>, --all, --smoke or --list")
    out = os.path.join(HERE, "results_smoke") if args.smoke else args.out
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    failures = []
    for group, name, module, extra, job_seeds in jobs:
        cmd = [sys.executable, "-m", module, *extra, "--seeds", *(args.seeds or job_seeds), "--out", out]
        if args.smoke:
            cmd.append("--smoke")
        if args.data_root:
            cmd += ["--data_root", args.data_root]
        print(f"\n=== [{group}] {name}\n    {' '.join(cmd)}", flush=True)
        if args.list:
            continue
        log = os.path.join(HERE, "logs", f"{name}{'_smoke' if args.smoke else ''}.log")
        t0 = time.time()
        with open(log, "a") as fh:
            fh.write(f"\n\n##### {time.ctime()}  {' '.join(cmd)}\n")
            fh.flush()
            rc = subprocess.call(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(f"    -> {'OK' if rc == 0 else f'FAILED (exit {rc})'} in {(time.time() - t0) / 60:.1f} min; log: {log}",
              flush=True)
        if rc != 0:
            failures.append(name)
    if failures:
        print(f"\nFAILED jobs: {failures} (see logs/)")
        sys.exit(1)


if __name__ == "__main__":
    main()
