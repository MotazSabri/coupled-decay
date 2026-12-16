"""Generate every number and table the TMLR paper uses, straight from the result files.

  python -m analysis.make_paper --results results --audit tools/audit --out paper/generated

Writes
  numbers.tex     \\pndef{<key>}{<value>} for every quantity; the paper prints them with \\pn{<key>}.
                  A key the paper asks for but this script did not write prints as a red ??<key> in the PDF,
                  so a missing or renamed result cannot slip into the draft silently.
  keys.txt        every key written, one per line (grep it while drafting).
  tab_*.tex       the tables, as tabular bodies included by the paper.

Formats: accuracies in percent with one decimal ("73.3"), differences in points with sign ("$-$3.9"),
p-values with three decimals ("0.012", or "$<$0.001"), wins as "0/3". Key tokens drop ':' and '_'
(adam_l2:1e-4 -> adaml21e-4, ewc_l100 -> ewcl100) so keys are safe inside \\csname.
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.utils import load_json, mean_std, paired_stats, spearman  # noqa: E402

OUT = {}


def tok(s):
    return str(s).replace("_", "").replace(":", "").replace("|", "-")


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def pts(d):
    if d is None:
        return "--"
    s = f"{100 * d:.1f}"
    if s in ("-0.0", "0.0"):
        return "0.0"
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s)


def pv(p):
    if p is None:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def put(key, val):
    if key in OUT and OUT[key] != val:
        raise RuntimeError(f"key written twice with different values: {key}")
    OUT[key] = val


def put_ms(prefix, values, scale=pct):
    ms = mean_std(values)
    put(prefix, scale(ms["mean"]))
    put(prefix + "sd", scale(ms["std"]) if ms["n"] > 1 else "--")
    return ms


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045}


def t975(df):
    if df in T975:
        return T975[df]
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(0.975, df))
    except Exception:
        return 1.96


def put_pair(prefix, xa, xb):
    """xa, xb: {seed: value}. Paired over common seeds: mean difference, wins of a, p (paired t), the 95% t-interval
    of the mean difference (/ci), its half-width (/hw) and the number of seeds (/n)."""
    common = sorted(set(xa) & set(xb))
    if len(common) < 2:
        return None
    d = np.array([xa[k] - xb[k] for k in common], dtype=float)
    ps = paired_stats([xa[k] for k in common], [xb[k] for k in common])
    hw = t975(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    put(prefix + "/diff", pts(ps["mean_diff"]))
    put(prefix + "/wins", f"{ps['wins_a']}/{ps['n']}")
    put(prefix + "/p", pv(ps.get("p_two_sided")))
    put(prefix + "/n", str(len(d)))
    put(prefix + "/hw", f"{100 * hw:.1f}")
    put(prefix + "/ci", f"[{pts(d.mean() - hw)}, {pts(d.mean() + hw)}]")
    return ps


def load(results, exp):
    return [load_json(p) for p in sorted(glob.glob(os.path.join(results, exp, "*.json")))]


def cell(key, sd=True):
    return f"\\pn{{{key}}}" + (f"\\,{{\\scriptsize$\\pm$\\pn{{{key}sd}}}}" if sd else "")


# ------------------------------------------------------------------------------------------------- E13
STRAT_NAME = {"uniform": "Fine-tune", "er": "ER", "ewcl100": "EWC", "lwf": "LwF", "der": "DER"}
OPT_NAME = {"sgd1e-4": "SGD, $\\lambda{=}10^{-4}$", "adam0": "Adam, no decay",
            "adaml21e-4": "Adam + L2 $10^{-4}$", "adaml25e-4": "Adam + L2 $5{\\times}10^{-4}$",
            "adaml2masked5e-4": "Adam + L2 $5{\\times}10^{-4}$, masked", "adamw0.05": "AdamW 0.05"}
MAIN_OPTS = ["sgd1e-4", "adam0", "adaml21e-4", "adaml25e-4", "adamw0.05"]
MAIN_STRATS = ["uniform", "er", "ewcl100", "lwf", "der"]


def e13(results, out_dir):
    runs = load(results, "e13_benchmark_optim")
    if not runs:
        print("no e13 results")
        return
    by = defaultdict(list)
    for r in runs:
        cb = r.get("cil_bias")
        if cb:   # class-IL recency-bias diagnostics (tier 11), flattened for the generic code below
            r["cil_wa"], r["cil_unit"] = cb["acc_wa"], cb["acc_unit"]
            r["cil_rec"], r["cil_recwa"] = cb["recency"], cb["recency_wa"]
            r["cil_normratio"] = 1.0 / cb["wa_gamma"]          # newest-task row norm / older rows' norm
        by[(r.get("benchmark", "cifar100-20t"), tok(r["strategy"]), tok(r["opt_spec"]), r["head"])].append(r)
    for (b, st, op, hd), rs in by.items():
        p = f"e13/{b}/{st}/{op}/{hd}"
        put(p + "/n", str(len(rs)))
        put_ms(p + "/acc", [r["final_avg_acc"] for r in rs])
        put_ms(p + "/probe", [r["final_avg_probe"] for r in rs])
        A = [r["accuracy_matrix"] for r in rs]
        put_ms(p + "/jl", [float(np.mean([a[j][j] for j in range(len(a))])) for a in A])
        put_ms(p + "/drop", [float(np.mean([a[j][j] - a[-1][j] for j in range(len(a) - 1)])) for a in A])
        three = lambda x: "--" if x is None else f"{x:.3f}"  # noqa: E731
        put_ms(p + "/norm", [float(np.mean(r["old_head_norm_ratio"][:-1])) for r in rs], scale=three)
        # the most recent old task (trained just before the last task): the one with the least time to decay
        put_ms(p + "/normlast", [float(r["old_head_norm_ratio"][-2]) for r in rs], scale=three)
        put(p + "/seeds", ", ".join(pct(r["final_avg_acc"]) for r in sorted(rs, key=lambda r: r["seed"])))
        if all("cil_wa" in r for r in rs):
            put_ms(p + "/cilwa", [r["cil_wa"] for r in rs])
            put_ms(p + "/cilunit", [r["cil_unit"] for r in rs])
            put_ms(p + "/cilrec", [r["cil_rec"] for r in rs])
            put_ms(p + "/cilrecwa", [r["cil_recwa"] for r in rs])
            put_ms(p + "/cilnormratio", [r["cil_normratio"] for r in rs], scale=three)
        if "task_il_final_avg" in rs[0] and rs[0].get("setting") == "class":
            put_ms(p + "/tilacc", [r["task_il_final_avg"] for r in rs])

    def seeds(b, st, op, hd, key):
        return {r["seed"]: r[key] for r in by.get((b, st, op, hd), []) if key in r}

    # every coupled optimiser against every other optimiser, same benchmark / strategy / head
    groups = defaultdict(set)
    for (b, st, op, hd) in by:
        groups[(b, st, hd)].add(op)
    for (b, st, hd), ops in groups.items():
        for oa in ops:
            if not oa.startswith(("adaml2", "adamw")):
                continue
            for ob in ops:
                if ob == oa:
                    continue
                for key, m in (("final_avg_acc", "acc"), ("final_avg_probe", "probe"), ("cil_wa", "cilwa"),
                               ("cil_unit", "cilunit")):
                    put_pair(f"e13d/{b}/{st}/{hd}/{oa}-vs-{ob}/{m}", seeds(b, st, oa, hd, key),
                             seeds(b, st, ob, hd, key))
    # head layouts against each other, same optimiser
    hgroups = defaultdict(set)
    for (b, st, op, hd) in by:
        hgroups[(b, st, op)].add(hd)
    for (b, st, op), hds in hgroups.items():
        for ha in hds:
            for hb in hds:
                if ha != hb:
                    for key, m in (("final_avg_acc", "acc"), ("final_avg_probe", "probe")):
                        put_pair(f"e13h/{b}/{st}/{op}/{ha}-vs-{hb}/{m}", seeds(b, st, op, ha, key),
                                 seeds(b, st, op, hb, key))
    # head-vs-probe ranking per benchmark and head
    # over the main grid only (MAIN_STRATS x MAIN_OPTS and, for the class-IL bench, whatever was run), so that
    # adding sweep points does not change what the statistic measures
    for b in sorted({k[0] for k in by}):
        for hd in ("shared", "separate"):
            keys = [k for k in by if k[0] == b and k[3] == hd
                    and (k[1] in MAIN_STRATS and k[2] in MAIN_OPTS or b.endswith("-cil"))]
            if len(keys) >= 4:
                rho = spearman([np.mean([r["final_avg_acc"] for r in by[k]]) for k in keys],
                               [np.mean([r["final_avg_probe"] for r in by[k]]) for k in keys])
                put(f"e13rank/{b}/{hd}/rho", f"{rho['rho']:.2f}")
                put(f"e13rank/{b}/{hd}/n", str(len(keys)))
    # learning-rate sweep: '<base>-alr<lr>' benchmarks; untagged base = lr 1e-3
    lrs = defaultdict(dict)                       # (base, st, op, hd) -> lr -> runs
    for (b, st, op, hd), rs in by.items():
        if op.startswith("sgd"):
            continue
        m = re.match(r"^(.*)-alr([0-9.e+-]+)$", b)
        base, lr = (m.group(1), float(m.group(2))) if m else (b, 1e-3)
        lrs[(base, st, op, hd)][lr] = rs
    best = {}
    for key, per in lrs.items():
        if len(per) < 2:
            continue
        blr = max((np.mean([r["final_avg_acc_val"] for r in rs]), lr) for lr, rs in per.items())[1]
        best[key] = (blr, per[blr])
        base, st, op, hd = key
        put(f"e13lr/{base}/{st}/{op}/{hd}/bestlr", f"{blr:g}")
        put_ms(f"e13lr/{base}/{st}/{op}/{hd}/best", [r["final_avg_acc"] for r in per[blr]])
        for lr, rs in per.items():
            put_ms(f"e13lr/{base}/{st}/{op}/{hd}/lr{lr:g}", [r["final_avg_acc"] for r in rs])
    for (base, st, op, hd), (blr, rs) in best.items():
        if not op.startswith("adaml2"):
            continue
        for (base2, st2, op2, hd2), (blr2, rs2) in best.items():
            if (base2, st2, hd2) == (base, st, hd) and op2.startswith("adamw"):
                put_pair(f"e13lr/{base}/{st}/{hd}/{op}-vs-{op2}/best",
                         {r["seed"]: r["final_avg_acc"] for r in rs}, {r["seed"]: r["final_avg_acc"] for r in rs2})

    tables_e13(out_dir, by)


def write(out_dir, name, lines):
    with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def tables_e13(out_dir, by):
    have = lambda b, st, op, hd: (b, st, op, hd) in by  # noqa: E731
    # main benchmark: head acc and probe acc, 20-task CIFAR-100, shared head
    for b, name in (("cifar100-20t", "tab_benchmark.tex"), ("cifar10-5t", "tab_cifar10.tex")):
        L = ["\\begin{tabular}{l" + "c" * len(MAIN_OPTS) + "}", "\\toprule",
             " & " + " & ".join(OPT_NAME[o] for o in MAIN_OPTS) + " \\\\", "\\midrule",
             f"\\multicolumn{{{len(MAIN_OPTS) + 1}}}{{l}}{{\\emph{{Final average accuracy, task-IL, trained head}}}} \\\\"]
        for st in MAIN_STRATS:
            L.append(STRAT_NAME[st] + " & " + " & ".join(
                cell(f"e13/{b}/{st}/{o}/shared/acc") if have(b, st, o, "shared") else "--" for o in MAIN_OPTS)
                + " \\\\")
        L += ["\\midrule", f"\\multicolumn{{{len(MAIN_OPTS) + 1}}}{{l}}{{\\emph{{Linear probe on final features "
                           "(head refit per task)}} \\\\"]
        for st in MAIN_STRATS:
            L.append(STRAT_NAME[st] + " & " + " & ".join(
                cell(f"e13/{b}/{st}/{o}/shared/probe") if have(b, st, o, "shared") else "--" for o in MAIN_OPTS)
                + " \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        write(out_dir, name, L)
    # sequence length: coupled minus AdamW 0.05, head acc and probe
    L = ["\\begin{tabular}{llccc}", "\\toprule", "Method & $\\lambda$ & 5 tasks & 10 tasks & 20 tasks \\\\",
         "\\midrule", "\\multicolumn{5}{l}{\\emph{Final accuracy, Adam + L2 minus AdamW 0.05 (points)}} \\\\"]
    benches = ["cifar100-5t", "cifar100-10t", "cifar100-20t"]
    for st in MAIN_STRATS:
        for lam in ("1e-4", "5e-4"):
            L.append(f"{STRAT_NAME[st]} & {lam} & " + " & ".join(
                f"\\pn{{e13d/{b}/{st}/shared/adaml2{lam}-vs-adamw0.05/acc/diff}}" for b in benches) + " \\\\")
    L += ["\\midrule", "\\multicolumn{5}{l}{\\emph{Linear probe, same contrast}} \\\\"]
    for st in MAIN_STRATS:
        L.append(f"{STRAT_NAME[st]} & 1e-4 & " + " & ".join(
            f"\\pn{{e13d/{b}/{st}/shared/adaml21e-4-vs-adamw0.05/probe/diff}}" for b in benches) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_length.tex", L)
    # future-head pre-erasure control
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{3}{c}{Final accuracy} & \\multicolumn{3}{c}{Linear probe} \\\\",
         "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "Method & Optimizer & shared & shared, re-init & separate & shared & shared, re-init & separate \\\\",
         "\\midrule"]
    for st in ("uniform", "lwf"):
        for o in ("adam0", "adaml21e-4", "adaml25e-4"):
            cs = []
            for m in ("acc", "probe"):
                for hd in ("shared", "shared_reinit", "separate"):
                    cs.append(cell(f"e13/cifar100-20t/{st}/{o}/{hd}/{m}") if have("cifar100-20t", st, o, hd) else "--")
            L.append(f"{STRAT_NAME[st]} & {OPT_NAME[o]} & " + " & ".join(cs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_reinit.tex", L)
    # learning-rate sweep (columns: every lr found)
    lr_cols = sorted({float(k.split("/lr")[1]) for k in OUT
                      if k.startswith("e13lr/cifar100-20t/") and "/lr" in k and not k.endswith("sd")})
    L = ["\\begin{tabular}{ll" + "c" * len(lr_cols) + "c}", "\\toprule",
         "Method & Optimizer & " + " & ".join(f"lr {lr:g}" for lr in lr_cols) + " & best lr \\\\", "\\midrule"]
    for st in ("uniform", "er", "lwf"):
        for o in ("adaml21e-4", "adamw0.05"):
            p = f"e13lr/cifar100-20t/{st}/{o}/shared"
            L.append(f"{STRAT_NAME[st]} & {OPT_NAME[o]} & " + " & ".join(
                cell(f"{p}/lr{lr:g}") if f"{p}/lr{lr:g}" in OUT else "--" for lr in lr_cols)
                + f" & \\pn{{{p}/bestlr}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_lr.tex", L)
    # optimiser state: reset (default) vs keep
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Final accuracy} & \\multicolumn{2}{c}{Old-head norm (mean)} & "
         "\\multicolumn{2}{c}{Old-head norm (last old task)} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Method & Optimizer & reset & keep & reset & keep & reset & keep \\\\", "\\midrule"]
    for st in ("uniform", "er", "lwf"):
        for o in ("adam0", "adaml21e-4", "adamw0.05"):
            a, k = f"e13/cifar100-20t/{st}/{o}/shared", f"e13/cifar100-20t-keep/{st}/{o}/shared"
            if not have("cifar100-20t-keep", st, o, "shared"):
                continue
            L.append(f"{STRAT_NAME[st]} & {OPT_NAME[o]} & {cell(a + '/acc')} & {cell(k + '/acc')} & "
                     f"\\pn{{{a}/norm}} & \\pn{{{k}/norm}} & \\pn{{{a}/normlast}} & \\pn{{{k}/normlast}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_state.tex", L)
    # per-seed values for the headline cells
    L = ["\\begin{tabular}{lll}", "\\toprule", "Method & Optimizer & final accuracy per seed (\\%), seed 0, 1, \\dots \\\\",
         "\\midrule"]
    for st in MAIN_STRATS:
        for o in MAIN_OPTS:
            if have("cifar100-20t", st, o, "shared"):
                L.append(f"{STRAT_NAME[st]} & {OPT_NAME[o]} & \\pn{{e13/cifar100-20t/{st}/{o}/shared/seeds}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_seeds.tex", L)
    # weight-decay sweep figure (pgfplots): final accuracy vs lambda, coupled vs decoupled, no-decay reference
    figs = []
    for st in ("er", "lwf"):
        def series(prefix):
            pts_ = []
            for (b, s, op, hd) in by:
                if b == "cifar100-20t" and s == st and hd == "shared" and op.startswith(prefix):
                    try:
                        lam = float(op[len(prefix):])     # skips adaml2masked..., adaml2silentonly...
                    except ValueError:
                        continue
                    if lam > 0:
                        rs = by[(b, s, op, hd)]
                        v = [100 * r["final_avg_acc"] for r in rs]
                        pts_.append((lam, float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0))
            return sorted(pts_)
        cp, dc = series("adaml2"), series("adamw")
        nd =by.get(("cifar100-20t", st, "adam0", "shared"))
        if not cp or not dc or not nd:
            continue
        ndm = 100 * float(np.mean([r["final_avg_acc"] for r in nd]))
        lo = min(x[0] for x in cp + dc) / 2
        hi = max(x[0] for x in cp + dc) * 2
        coords = lambda s: " ".join(f"({a:g},{m:.2f}) +- (0,{sd:.2f})" for a, m, sd in s)  # noqa: E731
        figs += [
            "\\begin{tikzpicture}",
            f"\\begin{{semilogxaxis}}[width=0.48\\linewidth,height=4.6cm,title={{{STRAT_NAME[st]}}},"
            "xlabel={weight decay $\\lambda$},ylabel={final accuracy (\\%)},"
            "legend style={font=\\scriptsize,at={(0.03,0.03)},anchor=south west},tick label style={font=\\scriptsize},"
            "label style={font=\\small},title style={font=\\small}]",
            f"\\addplot+[mark=*,error bars/.cd,y dir=both,y explicit] coordinates {{{coords(cp)}}};",
            "\\addlegendentry{Adam + L2 (coupled)}",
            f"\\addplot+[mark=square*,error bars/.cd,y dir=both,y explicit] coordinates {{{coords(dc)}}};",
            "\\addlegendentry{AdamW (decoupled)}",
            f"\\addplot[dashed,gray,domain={lo:g}:{hi:g}] {{{ndm:.2f}}};",
            "\\addlegendentry{Adam, no decay}",
            "\\end{semilogxaxis}", "\\end{tikzpicture}"]
    if figs:
        write(out_dir, "fig_decay.tex", figs)
    # class-incremental
    b = "cifar100-10t-cil"
    L = ["\\begin{tabular}{llcccc}", "\\toprule",
         "Method & Optimizer & class-IL acc. & with re-init & probe & old-row norm \\\\", "\\midrule"]
    for st in ("er", "der"):
        for o in MAIN_OPTS:
            ri = cell(f"e13/{b}/{st}/{o}/shared_reinit/acc") if have(b, st, o, "shared_reinit") else "--"
            L.append(f"{STRAT_NAME[st]} & {OPT_NAME[o]} & {cell(f'e13/{b}/{st}/{o}/shared/acc')} & {ri} & "
                     f"{cell(f'e13/{b}/{st}/{o}/shared/probe')} & \\pn{{e13/{b}/{st}/{o}/shared/norm}} \\\\")
        L.append("\\midrule" if st == "er" else "")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_cil.tex", [x for x in L if x])
    # class-IL recency bias (tier 11): plain, weight-aligned and unit-norm accuracy, recency share, row-norm ratio
    rows = [o for o in MAIN_OPTS if f"e13/{b}/er/{o}/shared/cilwa" in OUT]
    if rows:
        L = ["\\begin{tabular}{lcccccc}", "\\toprule",
             "Optimizer & class-IL acc. & + weight aligning & unit-norm rows & newest-task share & "
             "+ weight aligning & new/old row norm \\\\", "\\midrule"]
        for o in rows:
            k = f"e13/{b}/er/{o}/shared"
            L.append(f"{OPT_NAME[o]} & {cell(k + '/acc')} & {cell(k + '/cilwa')} & {cell(k + '/cilunit')} & "
                     f"\\pn{{{k}/cilrec}}\\% & \\pn{{{k}/cilrecwa}}\\% & \\pn{{{k}/cilnormratio}} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        write(out_dir, "tab_cilbias.tex", L)


# ------------------------------------------------------------------------------------------------- E10
CFG_NAME = {"hybrid_hh": "HybridNet", "layered_av": "LayeredNet", "resnet18_c100_50": "ResNet-18"}
# chance level of the Phase-1 task (protocol facts, not results): HybridNet half->half 5 classes, LayeredNet
# animals->vehicles 6 classes, ResNet-18 on a 50-class half of CIFAR-100
CHANCE = {"hybrid_hh": "20.0", "layered_av": "16.7", "resnet18_c100_50": "2.0"}
E10_MAIN = [("adam_l2|wd0.0001|separate_none", "Adam + L2 $10^{-4}$", "separate, \\texttt{None}"),
            ("adam_l2|wd0.0001|separate_zeros", "Adam + L2 $10^{-4}$", "separate, zeros"),
            ("adam_l2|wd0.0001|shared", "Adam + L2 $10^{-4}$", "shared"),
            ("adamw|wd0.0005|shared", "AdamW $5{\\times}10^{-4}$", "shared"),
            ("sgd|wd0.0005|shared", "SGD $5{\\times}10^{-4}$", "shared")]


def tab_e10_main(out_dir, cfg_prefix):
    """Compact head-erasure table for the main text: cfg_prefix = {cfg: key prefix of its group}."""
    L = ["\\begin{tabular}{lllcccc}", "\\toprule",
         "Model (chance) & Phase-2 optimizer & Head & old-head norm & end head & restored head & probe \\\\",
         "\\midrule"]
    for cfg in ("hybrid_hh", "layered_av", "resnet18_c100_50"):
        if cfg not in cfg_prefix:
            continue
        g = cfg_prefix[cfg]
        first = True
        for nm, opt_name, head_name in E10_MAIN:
            k = f"{g}/{tok(nm)}"
            if k + "/end" not in OUT:
                continue
            model = f"{CFG_NAME[cfg]} ({CHANCE[cfg]})" if first else ""
            first = False
            L.append(f"{model} & {opt_name} & {head_name} & \\pn{{{k}/norm}} & {cell(k + '/end')} & "
                     f"{cell(k + '/restored')} & {cell(k + '/probe')} \\\\")
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_e10_main.tex", L)
    for cfg, ch in CHANCE.items():
        put(f"e10/chance/{tok(cfg)}", ch)


def e10_from_summary(results, out_dir):
    """Fallback when the per-seed E10 files are not available: the aggregate summary (per config x variant mean
    and s.d.) plus the P1 accuracy / P1 probe printed in the same run's REPORT.md section headers. Paired seed
    statistics are not available this way, but the decomposition shares use means only (they are linear), so
    they equal the per-seed computation."""
    d = os.path.join(results, "e10_head_erasure_summary")
    sp, mp = os.path.join(d, "REPORT_summary.json"), os.path.join(d, "REPORT.md")
    if not (os.path.isfile(sp) and os.path.isfile(mp)):
        print("no e10 results")
        return
    summ = load_json(sp)["e10"]
    hdr = re.compile(r"^### (\S+) \(P1 (\S+), n=(\d+), P1 acc ([0-9.]+) ± ([0-9.]+), P1 probe ([0-9.]+) ± ([0-9.]+)\)")
    groups, in_e10 = {}, False
    for line in open(mp, encoding="utf-8"):
        if line.startswith("## "):
            in_e10 = line.startswith("## E10")
        m = hdr.match(line) if in_e10 else None
        if m:
            groups[m.group(1)] = {"p1o": m.group(2), "n": m.group(3), "p1acc": float(m.group(4)),
                                  "p1accsd": float(m.group(5)), "p1probe": float(m.group(6))}
    share_no, share_er = defaultdict(list), defaultdict(list)
    L = ["\\begin{tabular}{lllcccc}", "\\toprule",
         "Model & Phase-2 optimizer & Head & old-head norm & end head & restored head & probe \\\\", "\\midrule"]
    for cfg in sorted(groups):
        gi = groups[cfg]
        g = f"e10/{tok(cfg)}/{tok(gi['p1o'])}"
        put(g + "/p1acc", pct(gi["p1acc"]))
        put(g + "/p1accsd", pct(gi["p1accsd"]))
        put(g + "/n", gi["n"])
        for key in sorted(k for k in summ if k.startswith(cfg + "|")):
            nm = key[len(cfg) + 1:]
            s = summ[key]
            k = f"{g}/{tok(nm)}"
            three = lambda x: "--" if x is None else f"{x:.3f}"  # noqa: E731
            put(k + "/norm", three(s["old_head_norm_ratio"]["mean"]))
            put(k + "/normsd", three(s["old_head_norm_ratio"]["std"]))
            for m, fld in (("end", "retention_end_head"), ("restored", "retention_restored_head"),
                           ("probe", "retention_probe_refit")):
                put(f"{k}/{m}", pct(s[fld]["mean"]))
                put(f"{k}/{m}sd", pct(s[fld]["std"]))
            parts = nm.split("|")
            L.append(f"{cfg} & {parts[0]} {parts[1] if len(parts) > 1 else ''} & "
                     f"{parts[2] if len(parts) > 2 else ''} & \\pn{{{k}/norm}} & {cell(k + '/end')} & "
                     f"{cell(k + '/restored')} & {cell(k + '/probe')} \\\\".replace("_", "\\_"))
            end, res, prb = (s[f]["mean"] for f in ("retention_end_head", "retention_restored_head",
                                                    "retention_probe_refit"))
            lost = gi["p1acc"] - end
            if lost > 0.01:
                norm = s["old_head_norm_ratio"]["mean"]
                tgt = share_er if norm < 0.05 else (share_no if norm > 0.5 else None)
                if tgt is not None:
                    tgt["erasure"].append((res - end) / lost)
                    tgt["misfit"].append((prb - res) / lost)
                    tgt["featureloss"].append((gi["p1probe"] - prb) / lost)
                    tgt["featurelossabs"].append(gi["p1probe"] - prb)
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_e10.tex", L)
    tab_e10_main(out_dir, {cfg: f"e10/{tok(cfg)}/{tok(gi['p1o'])}" for cfg, gi in groups.items()})
    put("e10/source", "summary")
    _put_ranges(share_no, share_er)


def _put_ranges(share_no, share_er):
    for name, d in (("noerasure", share_no), ("erasure", share_er)):
        if not d:
            continue
        put(f"e10range/{name}/cells", str(len(d["misfit"])))
        for part, vals in d.items():
            sc = (lambda x: f"{x:.2f}") if part == "featurelossabs" else (lambda x: f"{100 * x:.0f}")
            put(f"e10range/{name}/{part}/min", sc(min(vals)))
            put(f"e10range/{name}/{part}/max", sc(max(vals)))


def e10(results, out_dir):
    runs = load(results, "e10_head_erasure")
    if not runs:
        e10_from_summary(results, out_dir)
        return
    by = defaultdict(list)
    for r in runs:
        by[(r["config"], r["p1_optimizer"])].append(r)
    share_no, share_er = defaultdict(list), defaultdict(list)
    L = ["\\begin{tabular}{lllcccc}", "\\toprule",
         "Model & Phase-2 optimizer & Head & old-head norm & end head & restored head & probe \\\\", "\\midrule"]
    for (cfg, p1o), rs in sorted(by.items()):
        names = list(rs[0]["variants"].keys())
        g = f"e10/{tok(cfg)}/{tok(p1o)}"
        put_ms(g + "/p1acc", [r["p1_acc"] for r in rs])
        put(g + "/n", str(len(rs)))
        for nm in names:
            pr = [(r, r["variants"][nm]) for r in rs if nm in r["variants"]]
            v = [x for _, x in pr]
            k = f"{g}/{tok(nm)}"
            put_ms(k + "/norm", [x["old_head_norm_ratio"] for x in v], scale=lambda x: "--" if x is None else f"{x:.3f}")
            for m, fld in (("end", "retention_end_head"), ("restored", "retention_restored_head"),
                           ("probe", "retention_probe_refit"), ("p2", "p2_acc")):
                put_ms(f"{k}/{m}", [x[fld] for x in v])
            parts = nm.split("|")
            L.append(f"{cfg} & {parts[0]} {parts[1] if len(parts) > 1 else ''} & "
                     f"{parts[2] if len(parts) > 2 else ''} & \\pn{{{k}/norm}} & {cell(k + '/end')} & "
                     f"{cell(k + '/restored')} & {cell(k + '/probe')} \\\\".replace("_", "\\_"))
            if all("p1_probe" in r for r, _ in pr):
                lost = np.mean([r["p1_acc"] - x["retention_end_head"] for r, x in pr])
                er = np.mean([x["retention_restored_head"] - x["retention_end_head"] for _, x in pr])
                mis = np.mean([x["retention_probe_refit"] - x["retention_restored_head"] for _, x in pr])
                fl = np.mean([r["p1_probe"] - x["retention_probe_refit"] for r, x in pr])
                if lost > 0.01:
                    norm = np.mean([x["old_head_norm_ratio"] for x in v])
                    tgt = share_er if norm < 0.05 else (share_no if norm > 0.5 else None)
                    if tgt is not None:
                        tgt["erasure"].append(er / lost)
                        tgt["misfit"].append(mis / lost)
                        tgt["featureloss"].append(fl / lost)
                        tgt["featurelossabs"].append(fl)
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_e10.tex", L)
    tab_e10_main(out_dir, {cfg: f"e10/{tok(cfg)}/{tok(p1o)}" for (cfg, p1o) in by})
    put("e10/source", "per-seed")
    _put_ranges(share_no, share_er)


# ------------------------------------------------------------------------------------------------- E12
def e12(results, out_dir):
    runs = load(results, "e12_silent_erasure")
    if not runs:
        print("no e12 results")
        return
    by = defaultdict(list)
    for r in runs:
        by[(r["config"], r["p1_optimizer"], r.get("p1_wd", 1e-4))].append(r)
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         "Phase 1 & $\\lambda$ & no decay & Adam + L2 & + masked & silent-only & AdamW 0.05 & gap closed \\\\",
         "\\midrule"]
    for (cfg, p1o, p1wd), rs in sorted(by.items()):
        deep = rs[0]["layers"][-1]
        g = f"e12/{tok(cfg)}/{tok(p1o)}{p1wd:g}"
        put(g + "/n", str(len(rs)))
        put(g + "/deep", deep.replace("_", ""))
        names = sorted({k for r in rs for k in r["variants"]})

        def fl(nm):
            return {r["seed"]: r["variants"][nm]["feature_loss"][deep] for r in rs if nm in r["variants"]}
        for nm in names:
            put_ms(f"{g}/{tok(nm)}/fl", list(fl(nm).values()))
            v = [r["variants"][nm] for r in rs if nm in r["variants"]]
            ratio = lambda kind, key: [x["units"].get(kind, {}).get(key) for x in v]  # noqa: E731
            two = lambda x: "--" if x is None else f"{x:.2f}"  # noqa: E731
            put_ms(f"{g}/{tok(nm)}/bnsilent", ratio("norm_scale", "ratio_silent"), scale=two)
            put_ms(f"{g}/{tok(nm)}/bnactive", ratio("norm_scale", "ratio_active"), scale=two)
            put_ms(f"{g}/{tok(nm)}/bnimpsilent", ratio("norm_scale", "ratio_p1important_silent"), scale=two)
            sil = [x["silent_fraction_per_epoch"][-1] for x in v if x.get("silent_fraction_per_epoch")]
            put_ms(f"{g}/{tok(nm)}/silent", sil, scale=lambda x: "--" if x is None else f"{100 * x:.0f}")
        wds = sorted({nm.split("|")[1] for nm in names if nm.startswith("adam_l2|")}, key=lambda w: float(w[2:]))
        for w in wds:
            wt = tok(w)
            for a, b in (("adam_l2", "adamw"), ("adam_l2", "adam_l2_masked"), ("adam_l2_silent_only", "adam_l2_masked")):
                put_pair(f"e12d/{g}/{wt}/{tok(a)}-vs-{tok(b)}", fl(f"{a}|{w}"), fl(f"{b}|{w}"))
            if "adam|wd0" in names:
                put_pair(f"e12d/{g}/{wt}/adaml2-vs-adam0", fl(f"adam_l2|{w}"), fl("adam|wd0"))
            l2, mk = fl(f"adam_l2|{w}"), fl(f"adam_l2_masked|{w}")
            # the decision rule fixed before running: masking must lower feature loss by >= 2 points in every seed
            red = [100 * (l2[s] - mk[s]) for s in sorted(set(l2) & set(mk))]
            if red:
                put(f"e12d/{g}/{wt}/rule/minred", f"{min(red):.1f}")
                put(f"e12d/{g}/{wt}/rule/nclear", str(sum(x >= 2.0 for x in red)))
                put(f"e12d/{g}/{wt}/rule/n", str(len(red)))
            # reference: AdamW at the same lambda if run, else AdamW at its usual strength (0.05)
            aw_nm = f"adamw|{w}" if f"adamw|{w}" in names else ("adamw|wd0.05" if "adamw|wd0.05" in names else None)
            aw = fl(aw_nm) if aw_nm else {}
            if aw_nm:
                put(f"e12d/{g}/{wt}/closedref", aw_nm.split("|")[1][2:])
            if l2 and mk and aw:
                gap = np.mean(list(l2.values())) - np.mean(list(aw.values()))
                if abs(gap) > 1e-9:
                    put(f"e12d/{g}/{wt}/closed", f"{100 * (np.mean(list(l2.values())) - np.mean(list(mk.values()))) / gap:.0f}")
            cs = []
            for vn in ("adam|wd0", f"adam_l2|{w}", f"adam_l2_masked|{w}", f"adam_l2_silent_only|{w}", "adamw|wd0.05"):
                cs.append(cell(f"{g}/{tok(vn)}/fl") if vn in names else "--")
            cs.append(f"\\pn{{e12d/{g}/{wt}/closed}}\\%" if f"e12d/{g}/{wt}/closed" in OUT else "--")
            p1 = {"sgd": "SGD", "adam_l2": "Adam + L2", "adam": "Adam"}.get(p1o, p1o)
            label = f"{CFG_NAME.get(cfg, cfg)}, {p1} {p1wd:g}".replace("_", "\\_")
            L.append(f"{label} & {w[2:]} & " + " & ".join(cs) + " \\\\")
        # strong AdamW
        for nm in names:
            if nm.startswith("adamw|") and float(nm.split("|")[1][2:]) >= 1e-2:
                ref = max((k for k in names if k.startswith("adam_l2|")), key=lambda k: float(k.split("|")[1][2:]),
                          default=None)
                if ref:
                    put_pair(f"e12d/{g}/{tok(ref)}-vs-{tok(nm)}", fl(ref), fl(nm))
        L.append("\\midrule")
    L[-1] = "\\bottomrule"
    L.append("\\end{tabular}")
    write(out_dir, "tab_e12.tex", L)


def e13_first_run(results):
    """The tier-9 class-IL ER files, kept after the tier-11 rerun replaced them (they did not reproduce bit-for-bit
    across sessions). Keys: e13first/<opt>-vs-adamw0.05/diff, e13first/reinitgain/diff (lambda 1e-4)."""
    runs = load(results, "e13_cil_first_run")
    if not runs:
        return
    by = defaultdict(dict)
    for r in runs:
        by[(tok(r["opt_spec"]), r["head"])][r["seed"]] = r["final_avg_acc"]
    aw = by.get(("adamw0.05", "shared"), {})
    for o in ("adaml21e-4", "adaml25e-4"):
        put_pair(f"e13first/{o}-vs-adamw0.05", by.get((o, "shared"), {}), aw)
    put_pair("e13first/reinitgain", by.get(("adaml21e-4", "shared_reinit"), {}), by.get(("adaml21e-4", "shared"), {}))


# ------------------------------------------------------------------------------------------------- E7 (EWC lambda)
def e7_lambda(results, out_dir):
    """EWC lambda sweep of the tier-4 E7 run (SGD, lr 0.05, 10 epochs per task), parsed from the E7 table of the
    same run's REPORT.md (shipped with the E10 summary). Keys: e7/<strategy>/{acc,accsd,forget}, e7/ewcval/picked."""
    p = os.path.join(results, "e10_head_erasure_summary", "REPORT.md")
    if not os.path.isfile(p):
        print("no E7 report")
        return
    in_e7 = False
    for line in open(p, encoding="utf-8"):
        if line.startswith("## "):
            in_e7 = line.startswith("## E7")
            continue
        if not in_e7 or not line.startswith("|"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        # only the main strategy table: strategy | n | final avg acc (mean ± s.d.) | forgetting | ...
        if c[0] in ("strategy",) or set(c[0]) <= {"-"} or len(c) < 4 or "±" not in c[2] or not c[1].isdigit():
            continue
        if not (c[0] in ("uniform", "er", "aps_lr") or c[0].startswith("ewc")):
            continue
        name = "ewcval" if c[0].startswith("ewc (lambda by val)") else tok(c[0])
        acc, sd = (float(x) for x in c[2].split("±"))
        put(f"e7/{name}/acc", pct(acc))
        put(f"e7/{name}/accsd", pct(sd))
        put(f"e7/{name}/forget", pct(float(c[3].split("±")[0])))
        put(f"e7/{name}/n", c[1])
        if name == "ewcval" and "picked:" in c[-1]:
            lams = [x.strip().replace("ewc_l", "") for x in c[-1].split("picked:")[1].split(",")]
            put("e7/ewcval/picked", ", ".join(lams))


# ------------------------------------------------------------------------------------------------- CGLB
def cglb(results, out_dir):
    """CGLB rerun (tools/cglb): parses the summary written by summarise_cglb.py (values already in %).
    Keys: cglb/<dataset>/<mode>/<method>/wd<wd>/{ap,apsd,af,afsd,n}, cglb/<dataset>/<mode>/<method>/gap/{ap,af}
    (wd 5e-4 minus wd 0, paired by repeat), cglb/did/<dataset>/<method>/{ap,af} (task-IL gap minus class-IL gap)."""
    p = os.path.join(results, "cglb", "combined_cpu_gpu_summary.txt")
    if not os.path.isfile(p):
        print("no cglb summary")
        return
    one = lambda x: f"{x:.1f}"  # noqa: E731
    sgn = lambda x: pts(x / 100)  # noqa: E731
    section = None
    rows = []
    for line in open(p, encoding="utf-8"):
        if line.startswith("==="):
            section = line.strip("= \n")
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) < 4 or cells[0] in ("dataset", "---") or set(cells[0]) <= {"-"}:
            continue
        ds = tok(cells[0])
        if section.startswith("Combined"):
            mode, meth, _, wd, n, ap, af = cells[1:8]
            k = f"cglb/{ds}/{mode}/{meth}/wd{wd}"
            apm, aps = (float(x) for x in ap.split("±"))
            afm, afs = (float(x) for x in af.split("±"))
            put(k + "/ap", one(apm)); put(k + "/apsd", one(aps))  # noqa: E702
            put(k + "/af", one(afm)); put(k + "/afsd", one(afs))  # noqa: E702
            put(k + "/n", n)
            rows.append((cells[0], mode, meth, wd, k))
        elif section.startswith("WD"):
            mode, meth, ap, af = cells[1:5]
            put(f"cglb/{ds}/{mode}/{meth}/gap/ap", sgn(float(ap)))
            put(f"cglb/{ds}/{mode}/{meth}/gap/af", sgn(float(af)))
        elif section.startswith("Difference"):
            meth, ap, af = cells[1:4]
            put(f"cglb/did/{ds}/{meth}/ap", sgn(float(ap)))
            put(f"cglb/did/{ds}/{meth}/af", sgn(float(af)))
    name = {"bare": "Fine-tune", "lwf": "LwF", "ewc": "EWC", "ergnn": "ER-GNN"}
    L = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{weight decay 0} & \\multicolumn{2}{c}{weight decay $5{\\times}10^{-4}$ (default)} "
         "& \\multicolumn{2}{c}{difference} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Scenario & Method & AP & AF & AP & AF & AP & AF \\\\", "\\midrule"]
    seen = []
    for dsn, mode, meth, wd, k in rows:
        if (dsn, mode, meth) in seen:
            continue
        seen.append((dsn, mode, meth))
        b = f"cglb/{tok(dsn)}/{mode}/{meth}"
        L.append(f"{'task-IL' if mode == 'taskIL' else 'class-IL'} & {name.get(meth, meth)} & "
                 f"\\pn{{{b}/wd0/ap}}\\,{{\\scriptsize$\\pm$\\pn{{{b}/wd0/apsd}}}} & \\pn{{{b}/wd0/af}} & "
                 f"\\pn{{{b}/wd5e-4/ap}}\\,{{\\scriptsize$\\pm$\\pn{{{b}/wd5e-4/apsd}}}} & \\pn{{{b}/wd5e-4/af}} & "
                 f"\\pn{{{b}/gap/ap}} & \\pn{{{b}/gap/af}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_cglb.tex", L)


# ------------------------------------------------------------------------------------------------- audit
def audit(audit_dir, out_dir):
    lab_p, ver_p = os.path.join(audit_dir, "audit_labels.csv"), os.path.join(audit_dir, "audit_verified.csv")
    if not os.path.isfile(lab_p):
        print("no audit labels")
        return
    labels = list(csv.DictReader(open(lab_p, encoding="utf-8")))
    c = Counter(r["label"] for r in labels)
    total = len(labels)
    analysable = total - c["no_code"]
    put("audit/total", str(total))
    put("audit/nocode", str(c["no_code"]))
    put("audit/analysable", str(analysable))
    for k, v in c.items():
        put(f"audit/label/{tok(k)}", str(v))
    flagged = sum(c[k] for k in ("adam_wd_literal", "adam_wd_variable", "adam_wd_unresolved", "adam_indirect"))
    put("audit/flagged", str(flagged))
    uses_adam = sum(v for k, v in c.items() if k.startswith("adam_"))
    put("audit/usesadam", str(uses_adam))
    if not os.path.isfile(ver_p):
        print("no audit_verified.csv")
        return
    ver = list(csv.DictReader(open(ver_p, encoding="utf-8")))
    vc = Counter(r["verdict"] for r in ver)
    confirmed = sum(v for k, v in vc.items() if k.startswith("confirmed"))
    main = vc["confirmed"]
    upper = confirmed + vc["likely"] + vc["unclear"]
    put("audit/verified", str(len(ver)))
    put("audit/confirmed", str(confirmed))
    put("audit/confirmedmain", str(main))
    put("audit/confirmedsmall", str(vc["confirmed (small)"]))
    put("audit/confirmedaux", str(vc["confirmed (auxiliary)"]))
    put("audit/likely", str(vc["likely"]))
    put("audit/unclear", str(vc["unclear"]))
    put("audit/notaffected", str(vc["not affected"]))
    put("audit/upper", str(upper))
    for k, n in (("confirmed", confirmed), ("confirmedmain", main), ("upper", upper)):
        put(f"audit/{k}/pct", f"{100 * n / analysable:.1f}")
    put("audit/confirmed/pctadam", f"{100 * confirmed / uses_adam:.0f}")
    lev_p = os.path.join(audit_dir, "audit_levels.csv")
    levels = {r["repo"]: r for r in csv.DictReader(open(lev_p, encoding="utf-8"))} if os.path.isfile(lev_p) else {}
    lc = Counter(r["level"] for r in levels.values())
    for k in ("A", "B", "C", "unresolved"):
        put(f"audit/level/{k}", str(lc[k]))
    put("audit/level/BorC", str(lc["B"] + lc["C"]))
    put("audit/level/n", str(len(levels)))
    sc = Counter(r["opt_state"].split(" ")[0] for r in levels.values())
    put("audit/state/kept", str(sc["kept"]))
    put("audit/state/reset", str(sc["reset"]))
    esc = lambda s: s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")  # noqa: E731
    order = {"C": 0, "B": 1, "unresolved": 2, "A": 3}
    rows = [r for r in ver if r["verdict"] == "confirmed"]
    rows.sort(key=lambda r: (order.get(levels.get(r["repo"], {}).get("level", "A"), 9), r["repo"].lower()))
    L = ["\\begin{tabular}{llllll}", "\\toprule",
         "Repository & Commit & Venue & $\\lambda$ & Level & Optimiser state \\\\", "\\midrule"]
    for r in rows:
        lv = levels.get(r["repo"], {})
        lam = re.split(r"[ (]", r["coupled_wd"].strip())[0]
        L.append(f"\\texttt{{{esc(r['repo'])}}} & \\texttt{{{lv.get('commit', '')[:7]}}} & {esc(r['venue_year'])} & "
                 f"{esc(lam)} & {esc(lv.get('level', '--'))} & {esc(lv.get('opt_state', '--'))} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    write(out_dir, "tab_audit.tex", L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--audit", default="tools/audit")
    ap.add_argument("--out", default="paper/generated")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    e13(args.results, args.out)
    e10(args.results, args.out)
    e12(args.results, args.out)
    cglb(args.results, args.out)
    e7_lambda(args.results, args.out)
    e13_first_run(args.results)
    audit(args.audit, args.out)
    with open(os.path.join(args.out, "numbers.tex"), "w", encoding="utf-8") as fh:
        fh.write("% generated by analysis/make_paper.py -- do not edit\n")
        for k in sorted(OUT):
            fh.write(f"\\pndef{{{k}}}{{{OUT[k]}}}\n")
    with open(os.path.join(args.out, "keys.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(f"{k}\t{OUT[k]}" for k in sorted(OUT)) + "\n")
    print(f"wrote {len(OUT)} numbers and the tables to {args.out}")


if __name__ == "__main__":
    main()
