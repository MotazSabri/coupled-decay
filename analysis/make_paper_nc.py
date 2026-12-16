"""Numbers and tables for the Neurocomputing version: everything make_paper.py writes, plus the new experiments.

  python -m analysis.make_paper_nc --results results --cglb2 results/cglb_v2 --audit tools/audit \
      --out paper/generated

Adds (same \\pn{} conventions as make_paper.py):
  e10p/...    paired head-erasure intervals in the two-phase protocol (restored head - end head, per seed)
  e13ewc/...  EWC with lambda_EWC chosen per optimiser on held-out training data
  e14/...     pretrained ViT (fine-tuning and frozen backbone): accuracy, decomposition, norms; e14d/ contrasts;
              e14lr/ each optimiser at its best learning rate
  e16/...     kept optimiser state: measured vs predicted half-life of silent head elements
  cglb2/...   CGLB rerun with independent seeds (run_cglb_v2.sh): AP/AF, decomposition; cglb2d/ contrasts
Tables: tab_vit.tex, tab_vit_sweep.tex, tab_e16.tex, tab_cglb2.tex, tab_ewc.tex.
"""
import argparse
import glob
import json
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import make_paper as mp  # noqa: E402
from analysis.make_paper import OUT, cell, load, put, put_ms, put_pair, tok, write  # noqa: E402

three = lambda x: "--" if x is None else f"{x:.3f}"  # noqa: E731
two = lambda x: "--" if x is None else f"{x:.2f}"  # noqa: E731


def old_mean(v):
    return float(np.mean(v[:-1])) if len(v) > 1 else float(v[0])


# ------------------------------------------------------------------------------------------------- E10 paired
def e10_paired(results):
    runs = load(results, "e10_head_erasure")
    by = defaultdict(list)
    for r in runs:
        by[(r["config"], r["p1_optimizer"])].append(r)
    for (cfg, p1o), rs in by.items():
        g = f"e10p/{tok(cfg)}/{tok(p1o)}"
        for nm in rs[0]["variants"]:
            end = {r["seed"]: r["variants"][nm]["retention_end_head"] for r in rs if nm in r["variants"]}
            res = {r["seed"]: r["variants"][nm]["retention_restored_head"] for r in rs if nm in r["variants"]}
            put_pair(f"{g}/{tok(nm)}/erasure", res, end)


# ------------------------------------------------------------------------------------------------- EWC tuned
def e13_ewc_tuned(results, out_dir):
    runs = load(results, "e13_benchmark_optim")
    cells = defaultdict(dict)       # opt -> lam -> {seed: run}
    for r in runs:
        if (r.get("benchmark") or "cifar100-20t") != "cifar100-20t" or r["head"] != "shared":
            continue
        m = re.match(r"ewc_l([0-9.e+-]+)$", r["strategy"])
        if m:
            cells[r["opt_spec"]].setdefault(float(m.group(1)), {})[r["seed"]] = r
    chosen = {}
    rows = []
    for spec in ("adam:0", "adam_l2:1e-4", "adamw:0.05"):
        lams = cells.get(spec, {})
        if len(lams) < 2:
            continue
        common = set.intersection(*[set(c) for c in lams.values()])
        score = {lam: np.mean([c[s]["final_avg_acc_val"] for s in common]) for lam, c in lams.items()}
        lb = max(score, key=score.get)
        chosen[spec] = lams[lb]
        k = f"e13ewc/{tok(spec)}"
        put(k + "/chosen", f"{lb:g}")
        put(k + "/nsel", str(len(common)))
        put_ms(k + "/acc", [r["final_avg_acc"] for r in lams[lb].values()])
        row = [mp.OPT_NAME.get(tok(spec), spec)]
        for lam in sorted(lams):
            kk = f"{k}/lam{lam:g}"
            put_ms(kk, [r["final_avg_acc"] for r in lams[lam].values()])
            put(kk + "/n", str(len(lams[lam])))
            row.append(cell(kk))
        rows.append((sorted(lams), row))
    acc = lambda c: {s: r["final_avg_acc"] for s, r in c.items()}  # noqa: E731
    if "adam_l2:1e-4" in chosen and "adamw:0.05" in chosen:
        put_pair("e13ewc/adaml21e-4-vs-adamw0.05", acc(chosen["adam_l2:1e-4"]), acc(chosen["adamw:0.05"]))
    if rows:
        lams = rows[0][0]
        L = ["\\begin{tabular}{l" + "c" * len(lams) + "}", "\\toprule",
             "Optimiser & " + " & ".join(f"$\\lambda_{{\\rm EWC}}={lam:g}$" for lam in lams) + " \\\\", "\\midrule"]
        L += [" & ".join(r) + " \\\\" for _, r in rows]
        L += ["\\bottomrule", "\\end{tabular}"]
        write(out_dir, "tab_ewc.tex", L)


# ------------------------------------------------------------------------------------------------- E14 ViT
E14_OPT = {"adam0": "Adam, no decay", "adaml21e-5": "Adam + L2 $10^{-5}$", "adaml21e-4": "Adam + L2 $10^{-4}$",
           "adaml21e-3": "Adam + L2 $10^{-3}$", "adamw0.01": "AdamW 0.01", "adamw0.05": "AdamW 0.05",
           "adamw0.1": "AdamW 0.1", "sgd1e-4": "SGD $10^{-4}$"}


def e14(results, out_dir):
    runs = load(results, "e14_vit_cl")
    if not runs:
        print("no e14 results")
        return
    by = defaultdict(dict)
    for r in runs:
        by[(r["benchmark"], tok(r["strategy"]), tok(r["opt_spec"]), r["head"])][r["seed"]] = r
    for (b, st, op, hd), cellr in by.items():
        rs = list(cellr.values())
        p = f"e14/{b}/{st}/{op}/{hd}"
        put(p + "/n", str(len(rs)))
        put_ms(p + "/acc", [r["final_avg_acc"] for r in rs])
        put_ms(p + "/val", [r["final_avg_acc_val"] for r in rs])
        put_ms(p + "/til", [r["task_il_final_avg"] for r in rs])
        put_ms(p + "/cil", [r["class_il_final_avg"] for r in rs])
        end = [old_mean(r["task_il_accuracy_matrix"][-1]) for r in rs]
        rest = [old_mean(r["restored_head_acc"]) for r in rs]
        pf = [old_mean(r["probe_acc_final"]) for r in rs]
        pe = [old_mean(r["probe_at_task_end"]) for r in rs]
        put_ms(p + "/end", end)
        put_ms(p + "/restored", rest)
        put_ms(p + "/probefinal", pf)
        put_ms(p + "/probeend", pe)
        put_ms(p + "/probe", [r["final_avg_probe"] for r in rs])
        put_ms(p + "/erasure", [a - b_ for a, b_ in zip(rest, end)])
        put_ms(p + "/misfit", [a - b_ for a, b_ in zip(pf, rest)])
        put_ms(p + "/floss", [a - b_ for a, b_ in zip(pe, pf)])
        put_ms(p + "/norm", [old_mean(r["old_head_norm_ratio"]) for r in rs], scale=three)
        put_ms(p + "/startnorm", [float(np.mean(r["row_norm_at_task_start"][1:])) for r in rs], scale=three)
        put_ms(p + "/rec", [r["recency_share"] for r in rs])
        put_pair(p + "/erasurepair", {s: old_mean(r["restored_head_acc"]) for s, r in cellr.items()},
                 {s: old_mean(r["task_il_accuracy_matrix"][-1]) for s, r in cellr.items()})
    groups = defaultdict(set)
    for (b, st, op, hd) in by:
        groups[(b, st, hd)].add(op)
    for (b, st, hd), ops in groups.items():
        for oa in ops:
            for ob in ops:
                if oa == ob:
                    continue
                for key, m in (("final_avg_acc", "acc"), ("final_avg_probe", "probe")):
                    put_pair(f"e14d/{b}/{st}/{hd}/{oa}-vs-{ob}/{m}",
                             {s: r[key] for s, r in by[(b, st, oa, hd)].items()},
                             {s: r[key] for s, r in by[(b, st, ob, hd)].items()})
    # cross-benchmark contrasts used in the text: kept vs reset state, frozen vs fine-tuned
    for st in ("uniform", "er"):
        for op in ("adam0", "adaml21e-4", "adamw0.05"):
            a, b_ = by.get(("finetune-cifar100-10t-keep", st, op, "shared")), by.get(("finetune-cifar100-10t", st, op, "shared"))
            if a and b_:
                put_pair(f"e14k/{st}/{op}/keep-vs-reset", {s: r["final_avg_acc"] for s, r in a.items()},
                         {s: r["final_avg_acc"] for s, r in b_.items()})
    # learning rate chosen on held-out data, fine-tuning task-IL
    for st in ("uniform", "er"):
        best = {}
        for op in ("adaml21e-4", "adamw0.05"):
            cand = {}
            for (b, s_, o_, hd), c in by.items():
                if s_ == st and o_ == op and hd == "shared" and b.startswith("finetune-cifar100-10t") \
                        and "-cil" not in b and "-keep" not in b:
                    cand[float(b.split("-alr")[1]) if "-alr" in b else 1e-4] = c
            if len(cand) < 2:
                continue
            common = set.intersection(*[set(c) for c in cand.values()])
            score = {lr: np.mean([c[s]["final_avg_acc_val"] for s in common]) for lr, c in cand.items()}
            lb = max(score, key=score.get)
            best[op] = cand[lb]
            put(f"e14lr/{st}/{op}/bestlr", f"{lb:g}")
            put(f"e14lr/{st}/{op}/nsel", str(len(common)))
            for lr, c in cand.items():
                put_ms(f"e14lr/{st}/{op}/lr{lr:g}", [r["final_avg_acc"] for r in c.values()])
        if len(best) == 2:
            put_pair(f"e14lr/{st}/adaml21e-4-vs-adamw0.05/best",
                     {s: r["final_avg_acc"] for s, r in best["adaml21e-4"].items()},
                     {s: r["final_avg_acc"] for s, r in best["adamw0.05"].items()})
    tables_e14(out_dir, by)


def tables_e14(out_dir, by):
    rows_spec = [("Full fine-tuning", "finetune-cifar100-10t", "uniform", "Fine-tune", "task"),
                 ("", "finetune-cifar100-10t", "er", "ER", "task"),
                 ("", "finetune-cifar100-10t-cil", "er", "ER, class-IL", "class"),
                 ("", "finetune-cifar100-10t-keep", "uniform", "Fine-tune, state kept", "task"),
                 ("", "finetune-cifar100-10t-keep", "er", "ER, state kept", "task"),
                 ("Frozen backbone", "frozen-cifar100-10t", "uniform", "Fine-tune (head only)", "task"),
                 ("", "frozen-cifar100-10t", "er", "ER (head only)", "task"),
                 ("", "frozen-cifar100-10t-keep", "uniform", "Fine-tune, state kept", "task")]
    L = ["\\begin{tabular}{llccccc}", "\\toprule",
         "Backbone & Method & Adam, no decay & Adam + L2 $10^{-4}$ & AdamW 0.05 & L2 $-$ AdamW [95\\% CI] & n \\\\",
         "\\midrule"]
    for grp, b, st, label, _ in rows_spec:
        keys = [f"e14/{b}/{st}/{op}/shared/acc" for op in ("adam0", "adaml21e-4", "adamw0.05")]
        if not all(k in OUT for k in keys):
            continue
        d = f"e14d/{b}/{st}/shared/adaml21e-4-vs-adamw0.05/acc"
        n = OUT.get(f"e14/{b}/{st}/adaml21e-4/shared/n", "--")
        cs = " & ".join(cell(k[:-4] + "/acc") for k in keys)
        L.append(f"{grp} & {label} & {cs} & \\pn{{{d}/diff}} \\pn{{{d}/ci}} & {n} \\\\")
        if grp == "" and b == "finetune-cifar100-10t-keep" and st == "er":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_vit.tex", L)
    # frozen decay sweep
    specs = ["adam0", "adaml21e-5", "adaml21e-4", "adaml21e-3", "adamw0.01", "adamw0.05", "adamw0.1", "sgd1e-4"]
    L = ["\\begin{tabular}{l" + "c" * len(specs) + "}", "\\toprule",
         "Method & " + " & ".join(E14_OPT[s] for s in specs) + " \\\\", "\\midrule"]
    for st, lab in (("uniform", "Fine-tune (head only)"), ("er", "ER (head only)")):
        cs = []
        for s in specs:
            k = f"e14/frozen-cifar100-10t/{st}/{s}/shared/acc"
            cs.append(cell(k[:-4] + "/acc") if k in OUT else "--")
        L.append(lab + " & " + " & ".join(cs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_vit_sweep.tex", L)


# ------------------------------------------------------------------------------------------------- E16
def e16(results, out_dir):
    runs = load(results, "e16_kept_state_onset")
    if not runs:
        print("no e16 results")
        return
    by = defaultdict(list)
    for r in runs:
        by[(r["config"], r["lam"])].append(r)
    marks = (1000, 2500, 5000)
    L = ["\\begin{tabular}{llccccc" + "c" * len(marks) + "}", "\\toprule",
         "$\\lambda$ & Phase-2 state & halved & measured/predicted & within $1.5\\times$ & Spearman $\\rho$ & "
         "P1 acc at end & " + " & ".join(f"norm @ {m}" for m in marks) + " \\\\", "\\midrule"]
    vname = {"reset": "reset", "keep": "kept", "adamw_keep": "kept, AdamW"}
    for (cfg, lam), rs in sorted(by.items()):
        for var in ("reset", "keep", "adamw_keep"):
            vs = [r["variants"][var] for r in rs if var in r["variants"]]
            if not vs:
                continue
            k = f"e16/{tok(cfg)}/lam{lam:g}/{tok(var)}"
            put(k + "/n", str(len(vs)))
            put(k + "/steps", str(vs[0]["steps_total"]))
            put_ms(k + "/halved", [v["frac_halved"] for v in vs], scale=lambda x: f"{100 * x:.0f}")
            put_ms(k + "/p1end", [v["acc_curve"][-1]["p1_acc"] for v in vs])
            if all("measured_over_predicted" in v for v in vs):
                put_ms(k + "/mop", [v["measured_over_predicted"]["median"] for v in vs], scale=two)
                put_ms(k + "/w15", [v["measured_over_predicted"]["frac_within_1.5x"] for v in vs],
                       scale=lambda x: f"{100 * x:.0f}")
                put_ms(k + "/rho", [v["spearman_pred_meas"]["rho"] for v in vs], scale=two)
                put(k + "/transient", str(int(np.mean([v.get("n_halved_in_transient", 0) for v in vs]))))
            steps = vs[0]["steps"]
            ncols = []
            for m in marks:
                i = min(int(np.searchsorted(steps, m)), len(steps) - 1)
                put_ms(f"{k}/norm{m}", [v["old_row_norm_ratio"][i] for v in vs], scale=two)
                if all("old_row_norm_ratio_predicted" in v for v in vs):
                    put_ms(f"{k}/pred{m}", [v["old_row_norm_ratio_predicted"][i] for v in vs], scale=two)
                    ncols.append(f"\\pn{{{k}/norm{m}}} (\\pn{{{k}/pred{m}}})")
                else:
                    ncols.append(f"\\pn{{{k}/norm{m}}}")
            has = f"{k}/mop" in OUT
            lt = {1e-4: "$10^{-4}$", 5e-4: "$5{\\times}10^{-4}$"}.get(lam, f"{lam:g}") if var == "reset" else ""
            L.append(f"{lt} & {vname[var]} & \\pn{{{k}/halved}}\\% & "
                     + (f"\\pn{{{k}/mop}} & \\pn{{{k}/w15}}\\% & \\pn{{{k}/rho}} & " if has else "-- & -- & -- & ")
                     + f"{cell(k + '/p1end')} & " + " & ".join(ncols) + " \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_e16.tex", L)


# ------------------------------------------------------------------------------------------------- CGLB v2
CG_ARM = {"adam_wd5e-4": "default", "adam_wd0": "nodecay", "adamw_wd0.05": "adamw", "adam_masked_wd5e-4": "masked"}
CG_ARM_NAME = {"default": "Adam + L2 $5{\\times}10^{-4}$ (default)", "nodecay": "Adam, no decay",
               "adamw": "AdamW 0.05", "masked": "Adam + L2, masked"}


def ap_af(m):
    m = np.asarray(m, dtype=float)
    T = m.shape[0]
    return float(np.mean(m[T - 1, :T])) / 100, float(np.mean([m[T - 1, j] - m[j, j] for j in range(T - 1)])) / 100


def cglb2(root, out_dir):
    if not root or not os.path.isdir(root):
        print("no cglb v2 results")
        return
    apaf = defaultdict(dict)        # (method, arm) -> seed -> (ap, af)
    dec = defaultdict(dict)         # (method, arm) -> seed -> old_task_means + reproduces
    for te in glob.glob(os.path.join(glob.escape(root), "GCN", "*", "seed*", "**", "te_*.pkl"), recursive=True):
        if "tsk_IL" not in te:
            continue
        rel = os.path.relpath(te, root).split(os.sep)
        arm, seed = CG_ARM.get(rel[1]), int(rel[2][4:])
        if arm is None:
            continue
        method = re.match(r"te_.+?_\d+_([A-Za-z]+)_", os.path.basename(te)).group(1)
        with open(te, "rb") as f:
            mats = pickle.load(f)
        apaf[(method, arm)][seed] = ap_af(mats[0])
    for dj in glob.glob(os.path.join(glob.escape(root), "GCN", "*", "seed*", "decomposition__*.json")):
        rel = os.path.relpath(dj, root).split(os.sep)
        arm, seed = CG_ARM.get(rel[1]), int(rel[2][4:])
        if arm is None:
            continue
        with open(dj) as f:
            d = json.load(f)
        r = d["repeats"][0]
        dec[(d["method"], arm)][seed] = {**r["old_task_means"], "reproduces": r["reproduces_cglb"],
                                         "dev": r["max_abs_dev_from_cglb"]}
    for (method, arm), v in apaf.items():
        k = f"cglb2/{method}/{arm}"
        put(k + "/n", str(len(v)))
        put_ms(k + "/ap", [x[0] for x in v.values()])
        put_ms(k + "/af", [x[1] for x in v.values()])
        put_ms(k + "/afabs", [-x[1] for x in v.values()])        # forgetting as a positive number, for prose
    for (method, arm), v in dec.items():
        k = f"cglb2/{method}/{arm}"
        for fld, key in (("end", "end"), ("restored", "restored"), ("probe_end", "probeend"),
                         ("probe_final", "probefinal"), ("head_erasure", "erasure"), ("misfit", "misfit"),
                         ("feature_loss", "floss")):
            put_ms(f"{k}/{key}", [x[fld] for x in v.values()])
        put_ms(k + "/norm", [x["norm_ratio"] for x in v.values()], scale=three)
        put(k + "/repro", f"{sum(x['reproduces'] for x in v.values())}/{len(v)}")
        put(k + "/maxdev", f"{100 * max(x['dev'] for x in v.values()):.2f}")
        put_pair(k + "/erasurepair", {s: x["restored"] for s, x in v.items()}, {s: x["end"] for s, x in v.items()})
    arms = ("default", "nodecay", "adamw", "masked")
    for method in {m for m, _ in apaf}:
        for a in arms:
            for b in arms:
                if a != b and (method, a) in apaf and (method, b) in apaf:
                    put_pair(f"cglb2d/{method}/{a}-vs-{b}/ap", {s: x[0] for s, x in apaf[(method, a)].items()},
                             {s: x[0] for s, x in apaf[(method, b)].items()})
        # share of the coupled cost that masking / AdamW recover
        d, nd = apaf.get((method, "default")), apaf.get((method, "nodecay"))
        if d and nd:
            gap = np.mean([nd[s][0] - d[s][0] for s in set(d) & set(nd)])
            for a in ("masked", "adamw"):
                x = apaf.get((method, a))
                if x:
                    rec = np.mean([x[s][0] - d[s][0] for s in set(d) & set(x)])
                    put(f"cglb2/{method}/{a}/recovered", f"{100 * rec / gap:.0f}")
    name = {"bare": "Fine-tune", "lwf": "LwF"}
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         "Method & Optimiser & AP & AF & end head & restored head & final-feature probe & old-row norm \\\\", "\\midrule"]
    for method in ("bare", "lwf"):
        for a in arms:
            k = f"cglb2/{method}/{a}"
            if f"{k}/ap" not in OUT:
                continue
            L.append(f"{name[method] if a == 'default' else ''} & {CG_ARM_NAME[a]} & {cell(k + '/ap')} & "
                     f"{cell(k + '/af')} & {cell(k + '/end')} & {cell(k + '/restored')} & {cell(k + '/probefinal')} & "
                     f"\\pn{{{k}/norm}} \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_cglb2.tex", L)
    for f in ("env.txt", "cglb_commit.txt"):
        p = os.path.join(root, f)
        if os.path.exists(p):
            put(f"cglb2/{f.split('.')[0]}", open(p).read().strip().replace("_", "\\_").replace("\n", "; "))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--cglb2", default="results/cglb_v2")
    ap.add_argument("--audit", default="tools/audit")
    ap.add_argument("--out", default="paper/generated")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    mp.e13(args.results, args.out)
    mp.e10(args.results, args.out)
    mp.e12(args.results, args.out)
    mp.audit(args.audit, args.out)
    e10_paired(args.results)
    e13_ewc_tuned(args.results, args.out)
    e14(args.results, args.out)
    e16(args.results, args.out)
    cglb2(args.cglb2, args.out)
    with open(os.path.join(args.out, "numbers.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by analysis/make_paper_nc.py -- do not edit\n")
        for k in sorted(OUT):
            fh.write(f"\\pndef{{{k}}}{{{OUT[k]}}}\n")
    with open(os.path.join(args.out, "keys.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(f"{k}\t{OUT[k]}" for k in sorted(OUT)) + "\n")
    print(f"wrote {len(OUT)} numbers and the tables to {args.out}")


if __name__ == "__main__":
    main()
