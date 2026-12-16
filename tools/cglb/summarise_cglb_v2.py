"""Summarise run_cglb_v2.sh output.  Usage: python summarise_cglb_v2.py <OUT> > cglb_v2_summary.md

Layout read: <OUT>/<backbone>/<opt>_wd<wd>/seed<s>/**/te_*.pkl (CGLB test matrices) and
             <OUT>/<backbone>/<opt>_wd<wd>/seed<s>/decomposition__*.json (decompose_cglb.py).
Prints (percent):
  1. AP / AF per backbone x dataset x mode x method x arm (mean ± s.d. over seeds, n);
  2. paired contrasts over common seeds: default (adam 5e-4) - no decay, adamw - no decay, default - adamw, with a 95%
     t-interval and the number of seeds in which the first arm is better;
  3. difference in differences: (task-IL default - no decay) - (class-IL default - no decay);
  4. task-IL decomposition of old-task accuracy: end head, restored head, probe after the task, probe at the end,
     head erasure, misfit, feature loss, old-row norm ratio, and whether the end-head numbers reproduce CGLB.
"""
import glob
import json
import math
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

try:
    from scipy import stats as _st

    def tcrit(df):
        return float(_st.t.ppf(0.975, df))
except Exception:  # pragma: no cover
    _T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}

    def tcrit(df):
        return _T.get(df, 1.96)


def ap_af(m):
    m = np.asarray(m, dtype=float)
    T = m.shape[0]
    return float(np.mean(m[T - 1, :T])), float(np.mean([m[T - 1, j] - m[j, j] for j in range(T - 1)]))


def parse(path):
    base = os.path.basename(path)
    mt = re.match(r"te_(.+?)_(\d+)_([A-Za-z]+)_", base)
    mode = "classIL" if "cls_IL" in path else ("taskIL" if "tsk_IL" in path else "?")
    return (mt.group(1), mode, mt.group(3)) if mt else (base, mode, "?")


def ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "–"
    a = np.asarray(v, float)
    return f"{a.mean():.1f} ± {a.std(ddof=1) if a.size > 1 else 0:.1f}"


def paired(a, b):
    """a, b: dict seed -> value. Mean difference a-b over common seeds, 95% t-CI, wins of a, n."""
    common = sorted(set(a) & set(b))
    d = np.asarray([a[s] - b[s] for s in common], float)
    if d.size == 0:
        return "–"
    if d.size == 1:
        return f"{d[0]:+.1f} (n=1)"
    h = tcrit(d.size - 1) * d.std(ddof=1) / math.sqrt(d.size)
    return f"{d.mean():+.1f} [{d.mean() - h:+.1f}, {d.mean() + h:+.1f}] ({int((d > 0).sum())}/{d.size})"


def main():
    root = sys.argv[1]
    res = defaultdict(lambda: defaultdict(dict))      # (bb, ds, mode, method) -> arm -> seed -> (AP, AF)
    dec = defaultdict(lambda: defaultdict(dict))      # (bb, ds, method) -> arm -> seed -> summary dict
    for te in glob.glob(os.path.join(glob.escape(root), "*", "*", "seed*", "**", "te_*.pkl"), recursive=True):
        rel = os.path.relpath(te, root).split(os.sep)
        bb, arm, seed = rel[0], rel[1], int(rel[2][4:])
        with open(te, "rb") as f:
            mats = pickle.load(f)
        if isinstance(mats, str):
            print(f"<!-- error file {te} -->")
            continue
        key = (bb,) + parse(te)
        res[key][arm][seed] = ap_af(mats[0])
    for dj in glob.glob(os.path.join(glob.escape(root), "*", "*", "seed*", "decomposition__*.json")):
        rel = os.path.relpath(dj, root).split(os.sep)
        bb, arm, seed = rel[0], rel[1], int(rel[2][4:])
        with open(dj) as f:
            d = json.load(f)
        r = d["repeats"][0]
        dec[(bb, d["dataset"], d["method"])][arm][seed] = {**r["old_task_means"],
                                                           "reproduces": r["reproduces_cglb"],
                                                           "max_dev": r["max_abs_dev_from_cglb"]}
    print("## CGLB, independent seeds (values in %)\n")
    print("### 1. AP / AF\n")
    print("| backbone | dataset | mode | method | arm | n | AP | AF |")
    print("|---|---|---|---|---|---|---|---|")
    for key in sorted(res):
        for arm in sorted(res[key]):
            v = res[key][arm]
            print(f"| {' | '.join(key)} | {arm} | {len(v)} | {ms([x[0] for x in v.values()])} | "
                  f"{ms([x[1] for x in v.values()])} |")
    print("\n### 2. Paired contrasts over seeds: AP difference [95% CI] (seeds where the first arm is higher / n)\n")
    print("| backbone | dataset | mode | method | default - no decay | adamw - no decay | default - adamw | "
          "masked - no decay | default - masked |")
    print("|---|---|---|---|---|---|---|---|---|")
    D, N, W, M = "adam_wd5e-4", "adam_wd0", "adamw_wd0.05", "adam_masked_wd5e-4"
    gap = {}
    for key in sorted(res):
        r = res[key]
        g = lambda arm: {s: v[0] for s, v in r.get(arm, {}).items()}  # noqa: E731
        print(f"| {' | '.join(key)} | {paired(g(D), g(N))} | {paired(g(W), g(N))} | {paired(g(D), g(W))} | "
              f"{paired(g(M), g(N))} | {paired(g(D), g(M))} |")
        common = sorted(set(g(D)) & set(g(N)))
        if common:
            gap[key] = {s: g(D)[s] - g(N)[s] for s in common}
    print("\n### 3. Difference in differences: (task-IL default - no decay) - (class-IL default - no decay), AP\n")
    print("| backbone | dataset | method | task-IL gap | class-IL gap | difference |")
    print("|---|---|---|---|---|---|")
    for (bb, ds, mode, m), gt in sorted(gap.items()):
        if mode != "taskIL" or (bb, ds, "classIL", m) not in gap:
            continue
        gc = gap[(bb, ds, "classIL", m)]
        print(f"| {bb} | {ds} | {m} | {np.mean(list(gt.values())):+.1f} | {np.mean(list(gc.values())):+.1f} | "
              f"{paired(gt, gc)} |")
    print("\n### 4. Task-IL decomposition of old-task accuracy (mean over old tasks, then over seeds)\n")
    print("Restored = final model with each old task's output rows put back to their values after that task "
          "(CGLB's own checkpoints). Head erasure = restored - end; misfit = probe at end - restored; "
          "feature loss = probe after the task - probe at end.\n")
    print("| backbone | dataset | method | arm | n | end head | restored | probe after task | probe at end | "
          "head erasure | misfit | feature loss | old-row norm | reproduces CGLB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(dec):
        for arm in sorted(dec[key]):
            v = list(dec[key][arm].values())
            f = lambda k: ms([None if x.get(k) is None else 100 * x[k] for x in v])  # noqa: E731
            nr = [x["norm_ratio"] for x in v if x.get("norm_ratio") is not None]
            print(f"| {' | '.join(key)} | {arm} | {len(v)} | {f('end')} | {f('restored')} | {f('probe_end')} | "
                  f"{f('probe_final')} | {f('head_erasure')} | {f('misfit')} | {f('feature_loss')} | "
                  f"{np.mean(nr):.3f} | {sum(x['reproduces'] for x in v)}/{len(v)} "
                  f"(max dev {100 * max(x['max_dev'] for x in v):.2f}) |")
    if dec:
        print("\nPaired: head erasure, default - no decay and default - adamw (points)\n")
        print("| backbone | dataset | method | default - no decay | default - adamw |")
        print("|---|---|---|---|---|")
        for key in sorted(dec):
            h = lambda arm: {s: 100 * x["head_erasure"] for s, x in dec[key].get(arm, {}).items()  # noqa: E731
                             if x.get("head_erasure") is not None}
            print(f"| {' | '.join(key)} | {paired(h(D), h(N))} | {paired(h(D), h(W))} |")


if __name__ == "__main__":
    main()
