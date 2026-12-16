"""E16 - Kept optimiser state: when does coupled Adam decay erase a silent head row, and does Appendix B predict it?

Proposition 1 / Appendix B predict that, if Adam's state is KEPT across a task switch, an element that becomes silent
(zero task gradient) is not erased at once: its second-moment estimate still remembers its old gradients g_old, and
its magnitude halves only after about
    s_1/2 = 2/(1-beta2) * ln(1 + (1-beta2) * g_old * ln2 / (2 * eta * lam))        (constant eta)
steps, whereas after an optimiser RESET it moves by ~eta per step from the first step.

Protocol (two-phase, shared head, CIFAR-10 animals -> vehicles, LayeredNet by default):
  Phase 1: Adam + coupled L2 (lam), lr 1e-3, cosine over --epochs_p1 epochs (as E10).
  Phase 2: --epochs_p2 epochs at CONSTANT lr (the formula assumes constant eta), old rows get zero-tensor gradients
           (shared head, logits sliced), variants:
             keep   the Phase-1 optimiser object continues (moments carried over)
             reset  a new Adam + L2 optimiser (fresh moments)
             adamw_keep  control: Phase 2 with AdamW(lam_w) after copying Adam's moments (decoupled decay; the
                         old rows should barely move)
Logged every --log_every steps: old-row norm ratio (to the switch), and per element of the old rows |w|; per epoch:
Phase-1 accuracy with the end head. From the per-element trajectories: the measured half-life (first logged step with
|w| <= |w_switch| / 2) and, for 'keep', the predicted half-life from each element's own v_hat at the switch
(g_old = sqrt(v_hat)). Summary: median measured/predicted ratio, Spearman rho across elements, fraction within a
factor 1.5, and the predicted vs measured row-norm curve (prediction integrated element by element).
"""
import copy
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.cli import TwoPhaseData, base_parser, finish_args  # noqa: E402
from common.models import build_model  # noqa: E402
from common.train import evaluate  # noqa: E402
from common.utils import already_done, result_path, save_json, set_seed, spearman  # noqa: E402

CONFIGS = {"layered_av": ("layered", "cifar10", "animals_to_vehicles"),
           "resnet18_c100_50": ("resnet18", "cifar100", "c100_50")}


def predicted_log_ratio(s, eta, lam, g_old, beta2):
    """ln(|w_s| / |w_0|) from Appendix B (continuous approximation, constant eta), per element."""
    return -(2 * eta * lam / ((1 - beta2) * g_old)) * (math.e ** ((1 - beta2) * s / 2) - 1)


def predicted_half_life(eta, lam, g_old, beta2):
    return 2 / (1 - beta2) * np.log1p((1 - beta2) * g_old * math.log(2) / (2 * eta * lam))


def measured_half_life(traj, steps):
    """traj: [L, E] |w| at logged steps (row 0 = the switch). First logged step with |w| <= |w_0|/2, else None."""
    w0 = traj[0]
    hit = traj <= 0.5 * w0[None]
    out = []
    for e in range(traj.shape[1]):
        idx = np.nonzero(hit[:, e])[0]
        out.append(float(steps[idx[0]]) if idx.size else None)
    return out


def old_rows(model, n_p1):
    return model.classifier.weight[:n_p1], model.classifier.bias[:n_p1]


def flat_old(model, n_p1):
    W, b = old_rows(model, n_p1)
    return torch.cat([W.detach().flatten(), b.detach()]).abs().float().cpu()


def adam_state_for_old_rows(opt, model, n_p1):
    """v_hat (bias-corrected) for the old rows' elements, in the order of flat_old()."""
    W, b = model.classifier.weight, model.classifier.bias
    out = []
    beta2 = opt.param_groups[0]["betas"][1]
    for p in (W, b):
        st = opt.state[p]
        step = float(st["step"])
        v = st["exp_avg_sq"][:n_p1] / (1 - beta2 ** step)
        out.append(v.flatten())
    return torch.cat(out).float().cpu(), beta2


def train_epoch(model, loader, opt, sl, clip=None):
    model.train()
    for x, y in loader:
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x)[:, sl[0]:sl[1]], y)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()


def main():
    ap = base_parser(__doc__)
    ap.add_argument("--configs", nargs="+", default=["layered_av"], choices=list(CONFIGS))
    ap.add_argument("--lams", type=float, nargs="+", default=[1e-4, 5e-4])
    ap.add_argument("--variants", nargs="+", default=["keep", "reset", "adamw_keep"])
    ap.add_argument("--lam_w", type=float, default=0.05, help="AdamW decay for the adamw_keep control")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs_p1", type=int, default=25)
    ap.add_argument("--epochs_p2", type=int, default=60)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--eval_every", type=int, default=2, help="epochs between Phase-1 accuracy evaluations")
    ap.add_argument("--transient", type=int, default=100,
                    help="steps after the switch during which Adam's first moment still carries Phase-1 gradients "
                         "(~10/(1-beta1)); elements that halve earlier are excluded from measured-vs-predicted")
    args = finish_args(ap.parse_args())
    e1, e2 = (2, 3) if args.smoke else (args.epochs_p1, args.epochs_p2)
    batch = 32 if args.smoke else args.batch
    log_every = 2 if args.smoke else args.log_every
    for cfg in args.configs:
        arch, dataset, task = CONFIGS[cfg]
        data = TwoPhaseData(dataset, task, args.data_root, args.device, args.smoke)
        sl1, sl2 = (0, data.n_p1), (data.n_p1, data.n_p1 + data.n_p2)
        clip = 1.0 if arch == "resnet18" else None
        for lam in args.lams:
            for seed in args.seeds:
                path = result_path(args.out, "e16_kept_state_onset", cfg, f"lam{lam:g}", f"s{seed}")
                if already_done(path, args.overwrite):
                    continue
                tag = f"[e16|{cfg}|lam{lam:g}|s{seed}]"
                set_seed(seed)
                model = build_model(arch, data.n_p1 + data.n_p2).to(args.device)
                opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=lam)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=e1)
                l1 = data.train_loader(1, batch, seed * 1000 + 1)
                for ep in range(e1):
                    train_epoch(model, l1, opt, sl1, clip)
                    sched.step()
                p1_acc = evaluate(model, data.eval_loader(data.p1_test), sl1)
                print(f"{tag} Phase 1 acc {p1_acc:.3f}", flush=True)
                S1 = copy.deepcopy(model.state_dict())
                O1 = copy.deepcopy(opt.state_dict())
                rec = {"experiment": "e16_kept_state_onset", "config": cfg, "arch": arch, "seed": seed, "lam": lam,
                       "lr": args.lr, "epochs_p1": e1, "epochs_p2": e2, "p1_acc": p1_acc, "variants": {}}
                for var in args.variants:
                    m = build_model(arch, data.n_p1 + data.n_p2).to(args.device)
                    m.load_state_dict(S1)
                    if var == "reset":
                        o = torch.optim.Adam(m.parameters(), lr=args.lr, weight_decay=lam)
                    elif var == "keep":
                        o = torch.optim.Adam(m.parameters(), lr=args.lr, weight_decay=lam)
                        o.load_state_dict(O1)
                    elif var == "adamw_keep":
                        o = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.lam_w)
                        sd = copy.deepcopy(O1)
                        for g_ in sd["param_groups"]:
                            g_["weight_decay"] = args.lam_w
                            g_["decoupled_weight_decay"] = True
                        o.load_state_dict(sd)
                    else:
                        raise ValueError(var)
                    for g_ in o.param_groups:      # constant lr in Phase 2 (the prediction assumes it)
                        g_["lr"] = args.lr
                    w0 = flat_old(m, data.n_p1)
                    v_hat, beta2 = adam_state_for_old_rows(o, m, data.n_p1) if var != "reset" else (None, 0.999)
                    W0n = float(torch.cat([t.detach().flatten() for t in old_rows(m, data.n_p1)]).norm())
                    traj, steps, norm_curve, acc_curve = [w0.numpy()], [0], [1.0], []
                    l2 = data.train_loader(2, batch, seed * 1000 + 2)
                    step = 0
                    for ep in range(e2):
                        m.train()
                        for x, y in l2:
                            o.zero_grad(set_to_none=True)
                            F.cross_entropy(m(x)[:, sl2[0]:sl2[1]], y).backward()
                            if clip:
                                torch.nn.utils.clip_grad_norm_(m.parameters(), clip)
                            o.step()
                            step += 1
                            if step % log_every == 0:
                                cur = flat_old(m, data.n_p1)
                                traj.append(cur.numpy())
                                steps.append(step)
                                norm_curve.append(float(torch.cat([t.detach().flatten() for t in
                                                                   old_rows(m, data.n_p1)]).norm()) / W0n)
                        if (ep + 1) % args.eval_every == 0 or ep == e2 - 1:
                            acc_curve.append({"epoch": ep + 1, "step": step,
                                              "p1_acc": evaluate(m, data.eval_loader(data.p1_test), sl1),
                                              "p2_acc": evaluate(m, data.eval_loader(data.p2_test), sl2)})
                    traj = np.stack(traj)
                    steps = np.asarray(steps)
                    meas = measured_half_life(traj, steps)
                    r = {"steps": steps.tolist(), "old_row_norm_ratio": norm_curve, "acc_curve": acc_curve,
                         "half_life_measured": meas, "steps_total": step,
                         "frac_halved": float(np.mean([h is not None for h in meas]))}
                    if v_hat is not None and var == "keep":
                        g_old = v_hat.sqrt().clamp_min(1e-30).numpy()
                        pred = predicted_half_life(args.lr, lam, g_old, beta2)
                        r["g_old_over_lam_w"] = np.percentile(g_old / np.maximum(lam * w0.numpy(), 1e-30),
                                                              [10, 50, 90]).tolist()
                        r["half_life_predicted"] = pred.tolist()
                        trans = 2 * log_every if args.smoke else args.transient
                        ok = [i for i, h in enumerate(meas) if h is not None and h >= trans]
                        r["n_halved_in_transient"] = int(sum(h is not None and h < trans for h in meas))
                        r["transient_steps"] = trans
                        if ok:
                            ratio = np.asarray([meas[i] / pred[i] for i in ok])
                            r["measured_over_predicted"] = {
                                "median": float(np.median(ratio)), "p10": float(np.percentile(ratio, 10)),
                                "p90": float(np.percentile(ratio, 90)),
                                "frac_within_1.5x": float(np.mean((ratio > 1 / 1.5) & (ratio < 1.5))),
                                "n": len(ok)}
                            r["spearman_pred_meas"] = spearman(pred[ok], np.asarray([meas[i] for i in ok]),
                                                               exact_max_n=0)
                        # predicted row-norm curve: integrate each element's predicted trajectory
                        lr_ = np.stack([predicted_log_ratio(s, args.lr, lam, g_old, beta2) for s in steps])
                        pw = w0.numpy()[None] * np.exp(np.maximum(lr_, -50))
                        r["old_row_norm_ratio_predicted"] = (np.sqrt((pw ** 2).sum(1)) /
                                                             np.sqrt((w0.numpy() ** 2).sum())).tolist()
                    rec["variants"][var] = r
                    print(f"{tag}[{var}] steps {step} norm end x{norm_curve[-1]:.3f} halved {r['frac_halved']:.2f} "
                          f"P1 acc end {acc_curve[-1]['p1_acc']:.3f}"
                          + (f" meas/pred median {r['measured_over_predicted']['median']:.2f}"
                             if "measured_over_predicted" in r else ""), flush=True)
                    del m, o
                save_json(rec, path)
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
