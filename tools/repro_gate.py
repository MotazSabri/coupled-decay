"""Reproducibility check: rerun a stored result with the final code and compare it bit-for-bit.

The reference cell (20-task Split CIFAR-100, ER, Adam + L2 1e-4, seed 3) was produced by the final code; rerunning it
under PyTorch 2.8.0+cu128 / cuDNN 9.10 on an RTX PRO 4500 Blackwell gave identical accuracy matrices, probe accuracies
and head norms (results/repro_check/gate_log.txt). Under PyTorch it differs. Results from the earliest code
revision (seeds 0-2 of the first benchmark tiers) do not reproduce bit-for-bit under either version; see
results/repro_check/repro_diag.txt and Supplementary Section S2.

Usage (about 3 minutes on one GPU):
  conda activate cl-decay && python tools/repro_gate.py --gpu 0
  add --compare_only to compare an existing scratch folder without rerunning
Exit code 0 = identical, 1 = differences (printed), 2 = the reference file is missing.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (reference file under <results>/e13_benchmark_optim, the e13 command that produced it)
CELLS = [
    ("er__adam_l2_wd1e-4__shared__s3.json",
     ["--strategies", "er", "--opts", "adam_l2:1e-4", "--heads", "shared", "--deterministic", "--seeds", "3"]),
]
REFERENCE_TORCH = "2.8.0"
KEYS = ["accuracy_matrix", "old_head_norm_ratio", "probe_acc_final", "final_avg_acc", "final_avg_acc_val"]


def compare(ref, new):
    diffs = []
    for k in KEYS:
        if k not in ref:
            continue
        if ref[k] != new.get(k):
            a, b = ref[k], new.get(k)
            if isinstance(a, list) and isinstance(b, list):
                fa = [x for row in a for x in (row if isinstance(row, list) else [row])]
                fb = [x for row in b for x in (row if isinstance(row, list) else [row])]
                md = max(abs(x - y) for x, y in zip(fa, fb)) if fa and len(fa) == len(fb) else None
                diffs.append(f"{k}: max |diff| = {md}")
            else:
                diffs.append(f"{k}: {a} vs {b}")
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--scratch", default=None, help="default results_repro_gate_<env>")
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--compare_only", action="store_true")
    args = ap.parse_args()
    args.scratch = args.scratch or os.path.join(HERE, "results_repro_gate")
    import torch
    tv = torch.__version__.split("+")[0]
    if tv != REFERENCE_TORCH:
        print(f"[note] torch {tv}; the reference was produced with {REFERENCE_TORCH}, so differences are expected")
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    status = 0
    for fname, cmd in CELLS:
        ref_p = os.path.join(args.results, "e13_benchmark_optim", fname)
        new_p = os.path.join(args.scratch, "e13_benchmark_optim", fname)
        if not os.path.exists(ref_p):
            print(f"[missing reference] {ref_p}")
            status = max(status, 2)
            continue
        if not args.compare_only and not os.path.exists(new_p):
            c = [sys.executable, "-m", "experiments.e13_benchmark_optim"] + cmd + ["--out", args.scratch]
            print("[run]", " ".join(c), flush=True)
            rc = subprocess.call(c, cwd=HERE, env=env)
            if rc != 0:
                print(f"[error] rerun failed (exit {rc})")
                status = 1
                continue
        with open(ref_p) as f:
            ref = json.load(f)
        with open(new_p) as f:
            new = json.load(f)
        d = compare(ref, new)
        env_ref = (ref.get("torch_version"), ref.get("cudnn_version"))
        env_new = (new.get("torch_version"), new.get("cudnn_version"))
        if d:
            status = max(status, 1)
            print(f"[DIFFERENT] {fname}  ref env {env_ref}  new env {env_new}")
            for line in d:
                print("     ", line)
        else:
            print(f"[IDENTICAL] {fname}  (env {env_new})")
    print(f"\nREPRODUCIBILITY CHECK (torch {tv}):", {0: "IDENTICAL to the stored result",
                     1: "DIFFERENT from the stored result (see docstring)",
                     2: "INCOMPLETE: the reference file is missing"}[status])
    sys.exit(status)


if __name__ == "__main__":
    main()
