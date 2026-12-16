"""E12 - Does Adam with coupled L2 erase backbone weights that the new task stops using?

Hypothesis (silence threshold). Under Adam + coupled L2, an element whose task gradient is below
lam*|w| is pushed to 0 at about lr per step regardless of lam. In Phase 2 the weights that matter only
for Phase 1 are exactly the ones whose gradient falls silent, so coupled Adam should erase Phase-1
features in the backbone (not only in the head, cf. E10), and this should show up as extra feature loss.

Design (per config, seed). Phase 1 once (as in E10). Every Phase-2 variant starts from the same
weights, uses SEPARATE heads with set_to_none=True (the old head gets no gradient and is untouched, so
any extra forgetting is in the backbone), the same lr (the Adam lr of the architecture) and schedule:
  adam                    no weight decay
  adam_l2                 coupled L2 (identical to torch.optim.Adam(weight_decay=lam))
  adam_l2_masked          coupled L2 only where the element is NOT silent   -> causal test, removes the pathway
  adam_l2_silent_only     coupled L2 only where the element IS silent       -> is the pathway sufficient?
  adamw                   decoupled decay
for each lam in --wds. Silence of an element at a step: |g_task| < c*lam*|w| (c = --c, default 1).

Measured:
  retention (old head), P2 acc, linear-probe accuracy on Phase-1 at EVERY layer at the end of Phase 1 and
  of Phase 2 (feature loss = P1 probe - P2 probe), CKA(P1 features, P2 features) per layer;
  per-epoch fraction of silent backbone elements;
  per unit (conv/linear output row, BN scale, BN shift): magnitude at the start and end of Phase 2,
  Phase-1 Fisher importance, and silence over Phase 2 = rms(task grad) / (lam_ref * rms(w at start)).
  Summaries: mean magnitude ratio for silent (< 1) vs active units, the same for Phase-1-important
  units (top quartile of Fisher within each tensor), Spearman(silence, ratio), and a binned curve of
  magnitude ratio against log10 silence.

Note on BatchNorm: a conv filter followed by BN is scale-invariant, so its shrinkage changes the function
only through the effective learning rate; the BN scale (norm_scale) is the unit's functional gain.
Both are reported.
"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import TwoPhaseData, base_parser, finish_args  # noqa: E402
from common.models import SplitHead, to_separate_heads  # noqa: E402
from common.runners import auto_lr, auto_optimizer, model_kwargs, run_phase1  # noqa: E402
from common.scores import extract, linear_cka, linear_probe  # noqa: E402
from common.silence import backbone_params, fisher_diag, make_variant, unit_rms, unit_values  # noqa: E402
from common.train import evaluate, layer_groups, train_phase  # noqa: E402
from common.utils import already_done, load_json, result_path, save_json, spearman  # noqa: E402

CONFIGS = {
    "layered_av": ("layered", "cifar10", "animals_to_vehicles"),
    "hybrid_hh": ("hybrid", "cifar10", "half_to_half"),
    "resnet18_c100_50": ("resnet18", "cifar100", "c100_50"),
}
KINDS = ("weight", "norm_scale", "norm_shift", "bias")
BINS = np.linspace(-3, 3, 13)  # log10 silence bins


def layer_probes(model, data, fit_ds, sl1, layers, seed):
    fa = extract(model, data.eval_loader(fit_ds), sl1, layers)
    ia = extract(model, data.eval_loader(data.p1_test), sl1, layers)
    acc = {l: linear_probe(fa["feats"][l], fa["y"], ia["feats"][l], ia["y"], seed=seed)[0] for l in layers}
    return acc, ia["feats"]


def unit_summary(units, lam_ref):
    """units: list of dicts with kind, tag, v0, v1, g_rms, w_rms0, imp. Returns summaries per kind."""
    out = {}
    for kind in KINDS:
        us = [u for u in units if u["kind"] == kind]
        if not us:
            continue
        v0 = np.concatenate([u["v0"] for u in us])
        v1 = np.concatenate([u["v1"] for u in us])
        sil = np.concatenate([u["g_rms"] / (lam_ref * np.maximum(u["w_rms0"], 1e-12)) for u in us])
        imp_top = np.concatenate([u["imp"] >= np.quantile(u["imp"], 0.75) for u in us])
        ok = v0 > 1e-8
        ratio = np.where(ok, v1 / np.maximum(v0, 1e-12), np.nan)
        silent = sil < 1.0
        r = {"n_units": int(ok.sum()), "silent_fraction": float(np.mean(silent[ok])),
             "ratio_mean": float(np.nanmean(ratio)),
             "ratio_silent": float(np.nanmean(ratio[silent & ok])) if (silent & ok).any() else None,
             "ratio_active": float(np.nanmean(ratio[~silent & ok])) if (~silent & ok).any() else None,
             "ratio_p1important_silent": (float(np.nanmean(ratio[silent & imp_top & ok]))
                                          if (silent & imp_top & ok).any() else None),
             "ratio_p1important_active": (float(np.nanmean(ratio[~silent & imp_top & ok]))
                                          if (~silent & imp_top & ok).any() else None),
             "frac_shrunk_below_half": float(np.nanmean(ratio[ok] < 0.5)),
             "spearman_logsilence_ratio": spearman(np.log10(np.maximum(sil[ok], 1e-12)), ratio[ok])["rho"]}
        idx = np.digitize(np.log10(np.maximum(sil[ok], 1e-12)), BINS)
        r["curve"] = [{"log10_silence_lo": float(BINS[i - 1]) if i > 0 else None,
                       "n": int((idx == i).sum()),
                       "ratio_mean": float(np.nanmean(ratio[ok][idx == i])) if (idx == i).any() else None}
                      for i in range(len(BINS) + 1)]
        out[kind] = r
    return out


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--configs", nargs="+", default=["layered_av", "resnet18_c100_50"], choices=list(CONFIGS))
    ap.add_argument("--p1_optimizer", default="auto")
    ap.add_argument("--variants", nargs="+",
                    default=["adam", "adam_l2", "adam_l2_masked", "adam_l2_silent_only", "adamw"])
    ap.add_argument("--wds", type=float, nargs="+", default=[1e-4, 5e-4, 1e-3])
    ap.add_argument("--lam_ref", type=float, default=5e-4, help="lam used to define silence for plain adam")
    ap.add_argument("--c", type=float, default=1.0, help="silence threshold multiplier")
    ap.add_argument("--epochs_p1", type=int, default=25)
    ap.add_argument("--epochs_p2", type=int, default=20)
    ap.add_argument("--fisher_batches", type=int, default=20)
    ap.add_argument("--clip", type=float, default=None)
    ap.add_argument("--p1_wd", type=float, default=None,
                    help="Phase-1 weight decay (default 1e-4). Use with --p1_optimizer adam_l2 to keep one optimiser "
                         "across the task switch; results go to a separate file tagged with p1 wd")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="explicit Phase-2 runs as name:wd (e.g. adamw:0.05 adam_l2:2e-4); overrides --variants/--wds")
    ap.add_argument("--extend", action="store_true",
                    help="add the runs that are missing from an existing result file (Phase 1 is retrained and must "
                         "reproduce the stored P1 accuracy; otherwise the new runs go to a separate __ext file)")
    args = finish_args(ap.parse_args())
    e1, e2 = (2, 2) if args.smoke else (args.epochs_p1, args.epochs_p2)
    batch = 32 if args.smoke else args.batch
    nfb = 2 if args.smoke else args.fisher_batches

    for cfg in args.configs:
        arch, dataset, task = CONFIGS[cfg]
        data = TwoPhaseData(dataset, task, args.data_root, args.device, args.smoke)
        sl1, sl2 = (0, data.n_p1), (data.n_p1, data.n_p1 + data.n_p2)
        p1_opt = auto_optimizer(arch, args.p1_optimizer)
        clip = args.clip if args.clip is not None else (1.0 if arch == "resnet18" else None)
        lr2 = auto_lr(arch, "adam_l2", None)
        for seed in args.seeds:
            p1tag = f"p1{p1_opt}" + ("" if args.p1_wd is None else f"_wd{args.p1_wd:g}")
            path = result_path(args.out, "e12_silent_erasure", cfg, p1tag, f"s{seed}")
            if args.runs:
                runs = [(r.split(":")[0], float(r.split(":")[1])) for r in args.runs]
            else:
                runs = [("adam", 0.0)] if "adam" in args.variants else []
                runs += [(v, w) for w in args.wds for v in args.variants if v != "adam"]
            old = None
            if args.extend and os.path.exists(path):
                old = load_json(path)
                runs = [(v, w) for v, w in runs if f"{v}|wd{w:g}" not in old["variants"]]
                if not runs:
                    print(f"  [skip] {path}: nothing to add", flush=True)
                    continue
            elif already_done(path, args.overwrite):
                continue
            tag = f"[e12|{cfg}|{p1tag}|s{seed}]"
            model, hist, _, _ = run_phase1(arch, model_kwargs(arch), data, seed, p1_opt,
                                           auto_lr(arch, p1_opt, None), e1, batch, args.device, track=False,
                                           clip=clip, wd=args.p1_wd, log_prefix=tag)
            if old is not None and abs(old["p1_acc"] - hist[-1]["acc"]) > 1e-9:
                print(f"{tag} WARNING: retrained P1 acc {hist[-1]['acc']:.4f} != stored {old['p1_acc']:.4f}; "
                      "new runs are written to a separate __ext file, not merged", flush=True)
                path = path.replace(".json", "__ext.json")
                old = None
            layers = model.LAYERS
            S1 = copy.deepcopy(model.state_dict())
            fit_ds = data.p1_train
            if len(fit_ds) > 10000:
                g = torch.Generator().manual_seed(seed)
                fit_ds = fit_ds.take(torch.randperm(len(fit_ds), generator=g)[:10000])
            p1_probe, f1 = layer_probes(model, data, fit_ds, sl1, layers, seed)
            fisher = fisher_diag(model, data.eval_loader(data.p1_train, batch=256), sl1, nfb)
            rec = old or {"experiment": "e12_silent_erasure", "config": cfg, "arch": arch, "seed": seed,
                          "p1_optimizer": p1_opt, "p1_wd": args.p1_wd if args.p1_wd is not None else 1e-4,
                          "p1_acc": hist[-1]["acc"], "lr_p2": lr2, "c": args.c,
                          "layers": layers, "p1_probe": p1_probe, "variants": {}}
            if old is not None:
                rec["extended_with"] = rec.get("extended_with", []) + [f"{v}|wd{w:g}" for v, w in runs]
            print(f"{tag} P1 acc {hist[-1]['acc']:.3f}; P1 probe "
                  + " ".join(f"{l}={v:.3f}" for l, v in p1_probe.items()), flush=True)
            for vname, lam in runs:
                name = f"{vname}|wd{lam:g}"
                lam_ref = lam if lam > 0 else args.lam_ref
                m = copy.deepcopy(model)
                m.load_state_dict(S1)
                to_separate_heads(m, [data.n_p1, data.n_p2])
                m.classifier.active = 1
                bp = backbone_params(m)
                start = {n: (unit_values(p).cpu().numpy(), unit_rms(p).cpu().numpy()) for n, p, _, _ in bp}
                opt = make_variant(vname, layer_groups(m, lr2), lr2, lam, lam_ref=lam_ref, c=args.c)
                sil_curve = []

                def eval_fn(m=m, opt=opt, sil_curve=sil_curve):
                    sil_curve.append(opt.pop_silent_fraction())
                    return {"p1_retention": evaluate(m, data.eval_loader(data.p1_test), sl1),
                            "p2_acc": evaluate(m, data.eval_loader(data.p2_test), sl2)}
                h2 = train_phase(m, data.train_loader(2, batch, seed * 1000 + 2), opt, e2, sl2, clip=clip,
                                 eval_fn=eval_fn, log_prefix=tag + f"[{name}]", zero_grad_none=True)
                if isinstance(m.classifier, SplitHead):
                    m.classifier.active = None
                p2_probe, f2 = layer_probes(m, data, fit_ds, sl1, layers, seed)
                units = []
                for n, p, kind, ltag in bp:
                    g2 = opt.g2.get(p)
                    if g2 is None:
                        continue
                    g_rms = unit_rms((g2 / max(opt.n_steps, 1)).sqrt()).cpu().numpy()
                    units.append({"kind": kind, "tag": ltag, "v0": start[n][0], "w_rms0": start[n][1],
                                  "v1": unit_values(p).cpu().numpy(), "g_rms": g_rms,
                                  "imp": unit_rms(fisher[n].sqrt()).cpu().numpy()})
                r = {"variant": vname, "wd": lam, "lam_ref": lam_ref,
                     "retention_end_head": h2[-1]["p1_retention"], "p2_acc": h2[-1]["p2_acc"],
                     "p2_probe": p2_probe,
                     "feature_loss": {l: p1_probe[l] - p2_probe[l] for l in layers},
                     "cka_p1_p2": {l: linear_cka(f1[l], f2[l]) for l in layers},
                     "silent_fraction_per_epoch": sil_curve,
                     "units": unit_summary(units, lam_ref),
                     "units_by_layer": {lt: unit_summary([u for u in units if u["tag"] == lt], lam_ref)
                                        for lt in layers}}
                rec["variants"][name] = r
                deep = layers[-1]
                us = r["units"].get("norm_scale") or r["units"].get("weight") or {}
                print(f"{tag}[{name}] ret={r['retention_end_head']:.3f} p2={r['p2_acc']:.3f} "
                      f"featloss({deep})={r['feature_loss'][deep]:.3f} silent={us.get('silent_fraction')} "
                      f"ratio silent/active={us.get('ratio_silent')}/{us.get('ratio_active')}", flush=True)
                del m, opt
            save_json(rec, path)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
