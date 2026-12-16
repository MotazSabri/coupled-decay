"""Building blocks shared by experiments: model presets, Phase-1 training with all trackers."""
import copy

import torch

from .models import build_model
from .summaries import summarise_history
from .train import DEFAULT_LR, PhaseTrackers, evaluate, layer_groups, make_optimizer, train_phase
from .utils import set_seed

VARIANTS = {  # LayeredNet ablations (reviewer: "is the boundary an artefact of width/depth?")
    "base": {}, "w0.5": {"width": 0.5}, "w2": {"width": 2.0}, "d6": {"depth": 6},
    "double": {"double": True},
}


def model_kwargs(arch, variant="base", alpha=0.0, skip_type="projection"):
    kw = dict(VARIANTS[variant]) if arch == "layered" else {}
    if arch == "layered" and alpha:
        kw["residual_alpha"] = alpha
    if arch == "layered" and skip_type != "projection":
        kw["skip_type"] = skip_type
    return kw


def auto_optimizer(arch, name):
    """'auto' reproduces what the original scripts actually ran for that architecture."""
    if name != "auto":
        return name
    return {"resnet18": "sgd", "vit_small": "adamw", "tinyvit": "adamw"}.get(arch, "adam_l2")


def auto_lr(arch, opt, lr):
    if lr is not None:
        return lr
    if arch == "vit_small":
        return 1e-4
    if arch == "tinyvit":
        return 1e-3
    return DEFAULT_LR[opt]


def auto_sketch(arch, sketch):
    if sketch is not None:
        return None if sketch <= 0 else sketch
    return 4096 if arch in ("resnet18", "vit_small") else None


def run_phase1(arch, mkw, data, seed, opt_name, lr, epochs, batch, device, track=True,
               gdc_every=25, gdc_n=64, gdc_modes=("vmap",), legacy_sketch=None, clip=None,
               wd=None, resize=None, amp=False, log_prefix="", smoke=False):
    """Train Phase 1 from seed. Returns (model, history, summary, init_state)."""
    if smoke:  # smoke runs have ~20 steps; with gdc_every=25 GDC was measured only once, at initialisation
        gdc_every = min(gdc_every, 3)
    set_seed(seed)
    n_out = data.n_p1 + data.n_p2
    model = build_model(arch, n_out, **mkw).to(device)
    init_state = copy.deepcopy(model.state_dict())
    sl1 = (0, data.n_p1)
    wd = (0.05 if arch == "vit_small" else 1e-4) if wd is None else wd
    opt = make_optimizer(opt_name, layer_groups(model, lr), lr, wd)
    loader = data.train_loader(1, batch, seed=seed * 1000 + 1, resize=resize)
    test_loader = data.eval_loader(data.p1_test, resize=resize)
    drift = None
    if track:
        g = torch.Generator().manual_seed(777)
        idx = torch.randperm(len(data.p1_test), generator=g)[:256]
        drift_ds = data.p1_test.take(idx)
        drift = next(iter(data.eval_loader(drift_ds, resize=resize, batch=256)))[0]
    trackers = PhaseTrackers(model, model.LAYERS, sl1, gdc_every=gdc_every if track else 0, gdc_n=gdc_n,
                             gdc_modes=gdc_modes, legacy=track, legacy_sketch=legacy_sketch,
                             activation=track, drift_batch=drift, seed=seed,
                             legacy_pca_every=5 if smoke else 100) if track else None
    gdc_init = None
    if track and gdc_every:
        # Baseline: per-sample GDC of the untrained network on one batch. Uses its own loader/generator,
        # so the training trajectory is identical to a run without this measurement.
        from .gdc import PerSampleGDC
        xi, yi = next(iter(data.train_loader(1, batch, seed=seed * 1000 + 99, resize=resize)))
        gdc_init = {l: v["gdc"] for l, v in PerSampleGDC(model, model.LAYERS).measure(xi[:gdc_n], yi[:gdc_n], sl1).items()}
    extra = (lambda m: m.reg_loss()) if arch == "moe" else None
    hist = train_phase(model, loader, opt, epochs, sl1, trackers, extra_loss=extra, clip=clip,
                       eval_fn=lambda: {"acc": evaluate(model, test_loader, sl1)},
                       log_prefix=log_prefix, amp=amp)
    summ = summarise_history(hist, model.LAYERS) if track else {}
    if trackers is not None:
        summ["tracker_time_s"] = trackers.times
    if gdc_init is not None:
        summ["gdc_at_init"] = gdc_init
    return model, hist, summ, init_state


def p1_feature_bank(model, data, layers, head_slice, resize=None, max_fit=None, seed=0):
    """Features for detectors/probes: Phase-1 train (no augmentation), Phase-1 test, Phase-2 test."""
    from .scores import extract
    fit_ds = data.p1_train
    if max_fit is not None and len(fit_ds) > max_fit:
        g = torch.Generator().manual_seed(seed)
        fit_ds = fit_ds.take(torch.randperm(len(fit_ds), generator=g)[:max_fit])
    return {"fit": extract(model, data.eval_loader(fit_ds, resize=resize), head_slice, layers),
            "id": extract(model, data.eval_loader(data.p1_test, resize=resize), head_slice, layers),
            "near": extract(model, data.eval_loader(data.p2_test, resize=resize), head_slice, layers),
            "fit_ds": fit_ds}


def run_phase2(model, data, seed, opt_name, lr, epochs, batch, mult=None, freeze=(), clip=None,
               wd=None, resize=None, amp=False, log_prefix="", arch=None, zero_grad_none=True):
    """Continue training `model` on Phase 2 (in place). mult: per-layer lr multipliers.
    freeze: layer tags whose parameters get no updates and whose BN statistics stay fixed.
    Records Phase-1 retention (masked head) and Phase-2 accuracy every epoch."""
    from .train import evaluate, layer_groups, make_optimizer, train_phase
    sl1, sl2 = (0, data.n_p1), (data.n_p1, data.n_p1 + data.n_p2)
    wd = (0.05 if arch == "vit_small" else 1e-4) if wd is None else wd
    frozen_params = []
    for n, p in model.named_parameters():
        if model.layer_of(n) in freeze and p.requires_grad:
            p.requires_grad_(False)
            frozen_params.append(p)
    groups = layer_groups(model, lr, mult)
    opt = make_optimizer(opt_name, groups, lr, wd)
    eval_modules = [getattr(model, l) for l in freeze if hasattr(model, l)]
    t1 = data.eval_loader(data.p1_test, resize=resize)
    t2 = data.eval_loader(data.p2_test, resize=resize)
    loader = data.train_loader(2, batch, seed=seed * 1000 + 2, resize=resize)
    extra = (lambda m: m.reg_loss()) if hasattr(model, "reg_loss") else None
    try:
        hist = train_phase(model, loader, opt, epochs, sl2, None, extra_loss=extra, clip=clip,
                           eval_fn=lambda: {"p1_retention": evaluate(model, t1, sl1),
                                            "p2_acc": evaluate(model, t2, sl2)},
                           log_prefix=log_prefix, amp=amp, eval_modules=eval_modules,
                           zero_grad_none=zero_grad_none)
    finally:
        for p in frozen_params:
            p.requires_grad_(True)
    return hist


def post_shift_analysis(model_before_state, model, data, layers, bank_before, probes_before, aps_by_layer,
                        resize=None, seed=0):
    """Compare a Phase-2-trained model with its Phase-1 state on Phase-1 data, per layer:
    weight displacement, CKA drift, APS drop, probe accuracy (refit) and frozen-probe accuracy."""
    from .scores import extract, linear_cka, linear_probe, apply_probe
    from .train import layer_snapshot
    sl1 = (0, data.n_p1)
    snap_after = layer_snapshot(model)
    tmp = copy.deepcopy(model)
    tmp.load_state_dict(model_before_state)
    snap_before = layer_snapshot(tmp)
    del tmp
    disp = {k: float((snap_after[k] - snap_before[k]).norm() / snap_before[k].norm().clamp_min(1e-12))
            for k in snap_before}
    fit_after = extract(model, data.eval_loader(bank_before["fit_ds"], resize=resize), sl1, layers)
    id_after = extract(model, data.eval_loader(data.p1_test, resize=resize), sl1, layers)
    out = {"weight_displacement": disp, "per_layer": {}}
    out["p1_retention_masked_head"] = float((id_after["logits"].argmax(1) == id_after["y"]).float().mean())
    for l in layers:
        Xb, Xa = bank_before["id"]["feats"][l], id_after["feats"][l]
        aps_b = float(aps_by_layer[l].score(Xb).mean())
        aps_a = float(aps_by_layer[l].score(Xa).mean())
        refit, _ = linear_probe(fit_after["feats"][l], fit_after["y"], Xa, id_after["y"], seed=seed)
        out["per_layer"][l] = {
            "cka_before_after": linear_cka(Xb, Xa),
            "aps_id_before": aps_b, "aps_id_after": aps_a, "aps_drop": aps_a - aps_b,
            "probe_refit_after": refit,
            "probe_frozen_after": apply_probe(probes_before[l], Xa, id_after["y"]),
        }
    return out


def aps_full_analysis(bank, ood, layers, head_W, head_b, K=32, K_sweep=(4, 8, 16, 32, 64, 128, "ev90", "ev95"), seed=0,
                      n_boot=0, probes=True):
    """Detectors at every layer + APS K sweep + Phase-1 probes. Returns (record, probes, aps_bases)."""
    from .scores import APS, auroc, correctness_metrics, evaluate_detectors, linear_probe
    rec = {"feature_dims": {l: int(bank["fit"]["feats"][l].shape[1]) for l in layers},
           "constant_layers": [l for l in layers
                               if float(bank["fit"]["feats"][l].var(0).sum()) < 1e-10],
           "detectors": evaluate_detectors(bank["fit"], bank["id"], ood, layers, K=K, head_W=head_W,
                                           head_b=head_b, n_boot=n_boot, seed=seed)}
    correct = (bank["id"]["logits"].argmax(1) == bank["id"]["y"]).numpy().astype(int)
    rec["K_sweep"] = {}
    for k in K_sweep:
        rec["K_sweep"][k] = {}
        for l in layers:
            a = APS(k).fit(bank["fit"]["feats"][l])
            s_id = a.score(bank["id"]["feats"][l])
            r = correctness_metrics(s_id, correct)
            for name, o in ood.items():
                r[f"auroc_ood_{name}"] = auroc(s_id, a.score(o["feats"][l]))
            r["effective_K"], r["degenerate_K_ge_dim"] = int(a.V.shape[0]), bool(a.degenerate)
            r["constant_feature"] = bool(a.constant)
            rec["K_sweep"][k][l] = r
    pr, aps = {}, {}
    if probes:
        rec["probe_p1"] = {}
        for l in layers:
            rec["probe_p1"][l], pr[l] = linear_probe(bank["fit"]["feats"][l], bank["fit"]["y"],
                                                     bank["id"]["feats"][l], bank["id"]["y"], seed=seed)
    for l in layers:
        aps[l] = APS(K).fit(bank["fit"]["feats"][l])
    return rec, pr, aps
