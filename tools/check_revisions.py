"""Which stored benchmark results (E13) does the final code reproduce bit-for-bit?

The E13 result files were written in several rounds; their recorded fields show eight file formats (groups A-H
below). This script reruns representative cells of each group with the current code and environment and compares
them with the stored files. A group whose cells are identical was produced by code equivalent to the final code; a
group whose cells differ must be rerun before its results are reported (rerun_groups.py lists the commands).

  python tools/check_revisions.py --list                 # groups, their benchmarks/seeds and the cells checked
  python tools/check_revisions.py --gpu 0                # run the checks (about 1 GPU-hour), print a verdict per group
  python tools/check_revisions.py --gpu 0 --groups D E   # some groups only

Reruns go to results_revision_check/ (never into results/). Run in the paper environment (environment.yml).
"""
import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results", "e13_benchmark_optim")
KEYS = ["accuracy_matrix", "old_head_norm_ratio", "probe_acc_final", "final_avg_acc", "final_avg_acc_val"]
N_CHECK = 2   # cells checked per group


def groups():
    """Group the stored files by the set of fields they record (one set per code revision / output format)."""
    sig = collections.defaultdict(list)
    for p in glob.glob(os.path.join(RES, "*.json")):
        with open(p) as fh:
            sig[tuple(sorted(json.load(fh)))].append(os.path.basename(p))
    ordered = sorted(sig.values(), key=lambda fs: (-len(fs), sorted(fs)[0]))
    return {chr(65 + i): sorted(fs) for i, fs in enumerate(ordered)}


def command(fname):
    """The e13 arguments that produce `fname` (<bench>__<strategy>__<opt>__<head>__s<seed>.json)."""
    parts = fname[:-5].split("__")
    bench = parts[0] if len(parts) == 5 else "cifar100-20t"
    strat, opt, head, seed = parts[-4], parts[-3], parts[-2], parts[-1][1:]
    a = []
    m = re.match(r"(cifar100|cifar10)-(\d+)t(.*)", bench)
    dataset, n_tasks, suffix = m.group(1), m.group(2), m.group(3)
    a += ["--dataset", dataset, "--n_tasks", n_tasks]
    if "-cil" in suffix:
        a += ["--setting", "class"]
    if "-keep" in suffix:
        a += ["--opt_state", "keep"]
    lr = re.search(r"-alr([0-9.e-]+)", suffix)
    if lr:
        a += ["--adam_lr", lr.group(1)]
    if strat.startswith("ewc_l"):
        a += ["--strategies", "ewc", "--ewc_lambda", strat[5:]]
    else:
        a += ["--strategies", strat]
    o = re.match(r"(adam_l2_masked|adam_l2|adamw|adam|sgd)_wd(.+)", opt)
    a += ["--opts", f"{o.group(1)}:{o.group(2)}", "--heads", head, "--seeds", seed, "--deterministic"]
    return a


def describe(fs):
    cells = collections.defaultdict(set)
    for f in fs:
        parts = f[:-5].split("__")
        cells[((parts[0] if len(parts) == 5 else "cifar100-20t"), parts[-2])].add(int(parts[-1][1:]))
    return "; ".join(f"{b}/{h} seeds {sorted(s)}" for (b, h), s in sorted(cells.items()))


def pick(fs):
    """Cells to check: Adam + L2 (1e-4) cells from N_CHECK different benchmarks where the group has several, else
    from different seeds."""
    pref = sorted(fs, key=lambda f: ("adam_l2_wd1e-4" not in f, len(f.split("__")) == 5,
                                     not (f.startswith("er__") or "__er__" in f), "__shared__" not in f, f))
    out, seen = [], set()
    for f in pref:
        parts = f[:-5].split("__")
        k = parts[0] if len(parts) == 5 else "cifar100-20t"
        if k not in seen:
            seen.add(k)
            out.append(f)
        if len(out) == N_CHECK:
            break
    for f in pref:   # a group with one benchmark: a second seed
        if len(out) == N_CHECK:
            break
        if f not in out and f.split("__")[-1] != out[0].split("__")[-1]:
            out.append(f)
    return out


def compare(ref, new):
    diffs = []
    for k in KEYS:
        if k in ref and ref[k] != new.get(k):
            diffs.append(k)
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--scratch", default=os.path.join(HERE, "results_revision_check"))
    args = ap.parse_args()
    G = groups()
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    verdict = {}
    for g, fs in G.items():
        if args.groups and g not in args.groups:
            continue
        cells = pick(fs)
        print(f"\n== group {g}: {len(fs)} files: {describe(fs)}")
        for f in cells:
            print(f"   check {f}\n         python -m experiments.e13_benchmark_optim {' '.join(command(f))}")
        if args.list:
            continue
        res = []
        for f in cells:
            new_p = os.path.join(args.scratch, "e13_benchmark_optim", f)
            if not os.path.exists(new_p):
                c = [sys.executable, "-m", "experiments.e13_benchmark_optim"] + command(f) + ["--out", args.scratch]
                if subprocess.call(c, cwd=HERE, env=env) != 0 or not os.path.exists(new_p):
                    print(f"   [error] rerun of {f} failed")
                    res.append("error")
                    continue
            with open(os.path.join(RES, f)) as fh:
                ref = json.load(fh)
            with open(new_p) as fh:
                new = json.load(fh)
            d = compare(ref, new)
            fa = (ref.get("final_avg_acc"), new.get("final_avg_acc"))
            print(f"   {'IDENTICAL' if not d else 'DIFFERENT'}  {f}" +
                  ("" if not d else f"  (fields {d}; final avg {fa[0]:.4f} stored vs {fa[1]:.4f} rerun)"))
            res.append("identical" if not d else "different")
        verdict[g] = ("REPRODUCES" if all(r == "identical" for r in res) else
                      "DOES NOT REPRODUCE" if "different" in res else "INCOMPLETE")
    if verdict:
        print("\nSummary:")
        for g, v in verdict.items():
            print(f"  group {g} ({len(G[g])} files): {v}")
        with open(os.path.join(args.scratch, "verdict.json"), "w") as fh:
            json.dump({g: {"verdict": v, "files": G[g]} for g, v in verdict.items()}, fh, indent=1)


if __name__ == "__main__":
    main()
