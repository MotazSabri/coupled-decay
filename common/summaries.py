"""Turn per-epoch histories into the quantities the paper reports."""
import numpy as np

from .utils import spearman

GDC_KINDS = ("gdc_vmap", "gdc_loop_eval", "gdc_loop_train", "gdc_xstep_raw", "gdc_legacy", "gdc_legacy_cumulative")
ACT_KINDS = ("act_act_gdc", "act_subspace_r2", "act_within_raw", "act_within_centered")


def signal_summary(history, kind, layers, window=5):
    """For one signal: per-epoch matrix, last-`window`-epoch mean, argmin/argmax per epoch,
    spread, and Spearman rho(signal, depth) on the window mean."""
    rows = [h.get(kind) for h in history]
    if not any(rows):
        return None
    mat = [[(r or {}).get(l) for l in layers] for r in rows]
    win = mat[-window:]
    win_mean = {}
    for j, l in enumerate(layers):
        vals = [r[j] for r in win if r[j] is not None]
        win_mean[l] = float(np.mean(vals)) if vals else None
    valid = {l: v for l, v in win_mean.items() if v is not None}
    per_epoch_argmin = []
    for r in mat:
        vv = {l: v for l, v in zip(layers, r) if v is not None}
        per_epoch_argmin.append(min(vv, key=vv.get) if vv else None)
    final = {l: v for l, v in zip(layers, mat[-1]) if v is not None}
    out = {"per_epoch": mat, "window": window, "window_mean": win_mean,
           "per_epoch_argmin": per_epoch_argmin, "final": final,
           "final_argmin": min(final, key=final.get) if final else None}
    if valid:
        out["argmin"] = min(valid, key=valid.get)
        out["argmax"] = max(valid, key=valid.get)
        out["spread"] = float(max(valid.values()) - min(valid.values()))
        srt = sorted(valid.values())
        out["argmin_margin"] = float(srt[1] - srt[0]) if len(srt) > 1 else None
        depth = [layers.index(l) for l in valid]
        out["rho_depth"] = spearman(list(valid.values()), depth)
    return out


def summarise_history(history, layers, window=5):
    kinds = [k for k in GDC_KINDS + ACT_KINDS if any(k in h for h in history)]
    out = {k: signal_summary(history, k, layers, window) for k in kinds}
    if any("weight_rel_change" in h for h in history):
        out["weight_rel_change"] = signal_summary(history, "weight_rel_change", layers, window)
    if any("cka_to_prev_epoch" in h for h in history):
        out["cka_to_prev_epoch"] = signal_summary(history, "cka_to_prev_epoch", layers, window)
    return out


def across_seeds(summaries, kind, layers):
    """Aggregate one signal over seeds: argmin counts, mean +- std of window means, spread."""
    got = [s[kind] for s in summaries if s.get(kind)]
    if not got:
        return None
    counts = {}
    for g in got:
        counts[g.get("argmin")] = counts.get(g.get("argmin"), 0) + 1
    per_layer = {}
    for l in layers:
        v = [g["window_mean"][l] for g in got if g["window_mean"].get(l) is not None]
        per_layer[l] = {"mean": float(np.mean(v)) if v else None,
                        "std": float(np.std(v, ddof=1)) if len(v) > 1 else None}
    spreads = [g["spread"] for g in got if g.get("spread") is not None]
    rhos = [g["rho_depth"]["rho"] for g in got if g.get("rho_depth") and g["rho_depth"]["rho"] is not None]
    return {"n_seeds": len(got), "argmin_counts": counts, "per_layer": per_layer,
            "spread_mean": float(np.mean(spreads)) if spreads else None,
            "spread_std": float(np.std(spreads, ddof=1)) if len(spreads) > 1 else None,
            "rho_depth_mean": float(np.mean(rhos)) if rhos else None,
            "rho_depth_values": rhos}
