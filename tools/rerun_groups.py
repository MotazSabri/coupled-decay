"""Rerun with the final code every E13 result of the groups that check_revisions.py found not to reproduce.

  python tools/rerun_groups.py --list                    # what would be rerun, and roughly how long it takes
  python tools/rerun_groups.py --gpu 0                   # rerun the groups marked DOES NOT REPRODUCE in
                                                         # results_revision_check/verdict.json
  python tools/rerun_groups.py --gpu 0 --groups B D E    # or name the groups explicitly

The stored files of a rerun group are first moved to results/superseded/e13_benchmark_optim/ (kept for the record,
never read by the paper generator); the reruns are written to results/e13_benchmark_optim/ under the same names,
so `python -m analysis.make_paper_nc` then regenerates every number from final-code results. Resumable: a file that
already exists in results/ is not rerun. Run in the paper environment (environment.yml), on the paper's GPU model
for bit-identical results.
"""
import argparse
import collections
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_revisions as cr  # noqa: E402

HERE = cr.HERE
SUPERSEDED = os.path.join(HERE, "results", "superseded", "e13_benchmark_optim")
MINUTES = {"20": 6.5, "10": 3.5, "5": 2.0}   # rough minutes per run on an RTX PRO 4500, by number of tasks


def batches(files):
    """Merge files that differ only in optimiser into one invocation (--opts a b c)."""
    out = collections.OrderedDict()
    for f in sorted(files):
        cmd = cr.command(f)
        i = cmd.index("--opts")
        key = tuple(cmd[:i + 1] + cmd[i + 2:])
        out.setdefault(key, []).append((cmd[i + 1], f))
    for key, items in out.items():
        key = list(key)
        i = key.index("--opts")
        yield key[:i + 1] + [o for o, _ in items] + key[i + 1:], [f for _, f in items]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    G = cr.groups()
    if args.groups is None:
        vp = os.path.join(HERE, "results_revision_check", "verdict.json")
        if not os.path.exists(vp):
            sys.exit("run tools/check_revisions.py first, or name the groups with --groups")
        with open(vp) as fh:
            v = json.load(fh)
        args.groups = [g for g, x in v.items() if x["verdict"] != "REPRODUCES"]
        # verdict.json records the file names, which stay valid after the groups are re-formed by reruns
        G = {g: v[g]["files"] for g in args.groups}
    files = [f for g in args.groups for f in G[g]]
    todo = list(batches(files))
    mins = sum(MINUTES.get(c[c.index("--n_tasks") + 1], 6.5) * len(fs) for c, fs in todo)
    print(f"groups {args.groups}: {len(files)} result files in {len(todo)} invocations, about {mins / 60:.0f} GPU-hours")
    if args.list:
        for c, fs in todo:
            print("  python -m experiments.e13_benchmark_optim " + " ".join(c))
        return
    env = dict(os.environ)
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.makedirs(SUPERSEDED, exist_ok=True)
    for f in files:   # move the old files aside once; a resumed run finds them already moved
        src = os.path.join(cr.RES, f)
        if os.path.exists(src) and not os.path.exists(os.path.join(SUPERSEDED, f)):
            shutil.move(src, os.path.join(SUPERSEDED, f))
    failed = []
    for k, (c, fs) in enumerate(todo, 1):
        if all(os.path.exists(os.path.join(cr.RES, f)) for f in fs):
            continue
        cmd = [sys.executable, "-m", "experiments.e13_benchmark_optim"] + c + ["--out", os.path.join(HERE, "results")]
        print(f"[{k}/{len(todo)}] {' '.join(c)}", flush=True)
        if subprocess.call(cmd, cwd=HERE, env=env) != 0:
            failed.append(" ".join(c))
    missing = [f for f in files if not os.path.exists(os.path.join(cr.RES, f))]
    print(f"\ndone: {len(files) - len(missing)}/{len(files)} files rerun" + (f"; FAILED: {failed}" if failed else ""))
    if not missing:
        print("next: python -m analysis.make_paper_nc && python tools/make_manifest.py")


if __name__ == "__main__":
    main()
