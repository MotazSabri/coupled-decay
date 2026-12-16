"""Head restoration and forgetting decomposition for finished CGLB task-IL runs (post hoc, no retraining).

CGLB saves the model after every task (`<result_path>/<subfolder>val_models/<config>_<repeat>_<task classes>.pkl`)
and its test phase only reloads them. For the configuration CGLB selected (the te_*.pkl file), this script loads
those models and, for every old task t, measures on the test nodes with CGLB's own `evaluate` (class-balanced):
  end         accuracy of the final model (must reproduce CGLB's reported matrix; checked, as is each checkpoint
              on its own task against CGLB's diagonal, which confirms the checkpoint order)
  restored    the final model with task t's output rows put back to their values after task t
              (the GCN output layer is linear in those rows, so this removes exactly the change to the head)
  probe_end   linear probe on the output layer's aggregated input features after task t
  probe_final the same probe on the final model
  norm_ratio  ||rows of t at the end|| / ||rows of t after task t||;  start_norm  ||rows of t before task t||
Decomposition (Eq. 2): head erasure = restored - end, misfit = probe_final - restored,
feature loss = probe_end - probe_final.

Usage (in the CGLB environment; unmodified CGLB layers move graphs to cuda, so --cpu needs a CPU-patched clone):
  python decompose_cglb.py --result_path OUT/adam_wd5e-4/seed1 --ncgl ~/CGLB/NCGL [--data_path ~/CGLB/NCGL/data]
Writes <result_path>/decomposition__<te file name>.json; skips files already done (--overwrite to redo).
Only task-IL runs are decomposed (in class-IL old rows get real gradients); class-IL te files are skipped.
"""
import argparse
import copy
import glob
import json
import os
import pickle
import re
import sys

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- model surgery (testable without dgl)
def out_linear(model):
    """The nn.Linear that maps the last layer's input to the class logits (GCNLayer.linear, GINConv.apply_func)."""
    last = model.gat_layers[-1]
    lins = [m for m in last.modules() if isinstance(m, nn.Linear)]
    if not lins:
        raise ValueError(f"no nn.Linear in the output layer {type(last).__name__}")
    return lins[-1]


def rows(lin, a, b):
    W = lin.weight[a:b]
    bias = lin.bias[a:b] if lin.bias is not None else None
    return W, bias


def rows_norm(lin, a, b):
    W, bias = rows(lin, a, b)
    v = W.detach().flatten() if bias is None else torch.cat([W.detach().flatten(), bias.detach()])
    return float(v.norm())


@torch.no_grad()
def with_rows_from(model, donor, a, b):
    """Copy of `model` whose output rows a:b are taken from `donor`."""
    m = copy.deepcopy(model)
    lm, ld = out_linear(m), out_linear(donor)
    lm.weight[a:b] = ld.weight[a:b]
    if lm.bias is not None:
        lm.bias[a:b] = ld.bias[a:b]
    return m


class _Capture(nn.Module):
    def forward(self, x):
        return x


@torch.no_grad()
def aggregated_inputs(model, g, features):
    """Input of the output Linear after the last layer's neighbourhood aggregation (the vector the output rows act
    on), obtained by running a copy of the model with that Linear replaced by the identity. Valid for GCN and GIN,
    whose last layer is linear in its Linear's output; returns None for other backbones."""
    if type(model.gat_layers[-1]).__name__ not in ("GCNLayer", "GINConv"):
        return None
    m = copy.deepcopy(model).eval()
    last = m.gat_layers[-1]
    lin = out_linear(m)
    for name, mod in last.named_modules():
        if mod is lin:
            parent = last
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], _Capture())
            break
    out = m(g, features)
    return out[0] if isinstance(out, tuple) else out


def balanced_acc(pred, y, classes):
    accs = [float((pred[y == c] == c).float().mean()) for c in classes if (y == c).any()]
    return float(np.mean(accs)) if accs else float("nan")


def probe(train_X, train_y, test_X, test_y, n_cls, seed=0, l2=1e-4, iters=300):
    """Multinomial logistic regression on standardised features (full-batch L-BFGS), class-balanced test accuracy."""
    dev = train_X.device
    mu, sd = train_X.mean(0), train_X.std(0).clamp_min(1e-6)
    Z, Zt = (train_X - mu) / sd, (test_X - mu) / sd
    torch.manual_seed(seed)
    W = torch.zeros(n_cls, Z.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(Z @ W.T + b, train_y) + 0.5 * l2 * W.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    pred = (Zt @ W.detach().T + b.detach()).argmax(1)
    return balanced_acc(pred, test_y, range(n_cls))


def _legacy_dgl_aliases():
    """Pickles written by DGL < 1.0 refer to dgl.heterograph.DGLHeteroGraph; map it to the current class.
    Note: `import dgl.heterograph as m` would bind dgl's *function* `heterograph` (it shadows the submodule in
    dgl/__init__.py), so the module that pickle looks in is taken from importlib / sys.modules instead."""
    try:
        import importlib
        import dgl
        mod = importlib.import_module("dgl.heterograph")
        if not hasattr(mod, "DGLHeteroGraph"):
            mod.DGLHeteroGraph = dgl.DGLGraph
    except ImportError:
        pass


# --------------------------------------------------------------------------- CGLB file layout
def parse_te(path):
    base = os.path.basename(path)
    mt = re.match(r"te_(.+?)_(\d+)_([A-Za-z]+)_", base)
    if not mt:
        raise ValueError(f"cannot parse {base}")
    return mt.group(1), int(mt.group(2)), mt.group(3)


def model_files(result_path, te_path, ite):
    """Saved per-task models of repeat `ite` for the configuration of `te_path`, sorted by task."""
    sub = os.path.dirname(os.path.relpath(te_path, result_path))
    config = os.path.basename(te_path)[:-4].replace("te_", "val_", 1)
    pat = os.path.join(glob.escape(os.path.join(result_path, sub, "val_models")), glob.escape(f"{config}_{ite}_") + "*")
    files = [f for f in glob.glob(pat) if f.endswith(".pkl") or f.endswith(".pt")]
    # one file per task: prefer the pickled model, else CGLB's state-dict fallback
    by_task = {}
    for f in sorted(files, key=lambda x: x.endswith(".pt")):
        by_task.setdefault(task_cls_of(f), f)
    files = list(by_task.values())

    def first_cls(f):
        c = task_cls_of(f)
        return int(c.strip("[]").split(",")[0]) if c else 10 ** 9

    return sorted(files, key=first_cls)


def backbone_of(path):
    m = re.search(r"_(GCN|GIN|GAT)_", os.path.basename(path))
    return m.group(1) if m else None


def rebuild_from_state_dict(sd, backbone, gnns=None):
    """CGLB falls back to torch.save(state_dict) when pickling the model fails (common with newer DGL / Python).
    Rebuild its GCN or GIN with the layer sizes read from the state dict (dropout is irrelevant in eval mode)."""
    import types
    if gnns is None:
        import Backbones.gnns as gnns
    key = {"GCN": "linear", "GIN": "apply_func"}.get(backbone)
    if key is None:
        raise RuntimeError(f"cannot rebuild a {backbone} from a state dict; only GCN and GIN are supported")
    shapes = []
    i = 0
    while f"gat_layers.{i}.{key}.weight" in sd:
        shapes.append(tuple(sd[f"gat_layers.{i}.{key}.weight"].shape))   # (out, in)
        i += 1
    if not shapes:
        raise RuntimeError(f"no gat_layers.*.{key}.weight in the state dict (keys: {list(sd)[:6]} ...)")
    bb_args = {"h_dims": [o for o, _ in shapes[:-1]], "dropout": 0.0, "batch_norm": False}
    a = types.SimpleNamespace(d_data=shapes[0][1], n_cls=shapes[-1][0], backbone=backbone,
                              GCN_args=bb_args, GIN_args=bb_args)
    model = (gnns.GCN if backbone == "GCN" else gnns.GIN)(a)
    model.load_state_dict(sd)      # strict: fails loudly if the architecture does not match
    return model


def load_model(path, device):
    if path.endswith(".pt"):
        sd = torch.load(path, map_location="cpu")
        return rebuild_from_state_dict(sd, backbone_of(path)).to(device).eval()
    with open(path, "rb") as f:
        return pickle.load(f).to(device).eval()


def task_cls_of(path):
    """'[0, 1]' from '<config>_<repeat>_[0, 1].pkl' (CGLB writes str(list))."""
    m = re.search(r"_(\[[\d, ]+\])\.(pkl|pt)$", os.path.basename(path))
    return m.group(1) if m else None


def decompose_file(te_path, result_path, data_path, device, evaluate, log=print):
    ds, npt, method = parse_te(te_path)
    with open(te_path, "rb") as f:
        mats = pickle.load(f)
    if isinstance(mats, str):
        raise RuntimeError(f"{te_path} holds an error trace, not results")
    out = {"te_file": os.path.relpath(te_path, result_path), "dataset": ds, "method": method,
           "classes_per_task": npt, "repeats": []}
    for ite, mat in enumerate(mats):
        files = model_files(result_path, te_path, ite)
        mat = np.asarray(mat, dtype=float)
        T = mat.shape[0]
        if len(files) != T:
            raise RuntimeError(f"repeat {ite}: found {len(files)} saved models for {T} tasks "
                               f"(were val_models deleted?)")
        models = [load_model(f, device) for f in files]
        final = models[-1]
        lin_f = out_linear(final)
        rec = {k: [] for k in ("end", "restored", "probe_end", "probe_final", "norm_ratio", "start_norm",
                               "cglb_reported")}
        max_dev = 0.0
        for t in range(T):
            cls_t = task_cls_of(files[t])
            with open(os.path.join(data_path, "no_inter_tsk_edge", f"{ds}_{cls_t}.pkl"), "rb") as f:
                g, ids_per_cls, (train_ids, valid_ids, test_ids) = pickle.load(f)
            g = g.to(device=device)
            feats, labels = g.srcdata["feat"], g.dstdata["label"].squeeze()
            cls_list = [int(c) for c in cls_t.strip("[]").split(",")]
            a, b = min(cls_list), max(cls_list) + 1          # CGLB's task-IL label offsets for this task
            lab = labels - a
            ids_test = [list(set(ids).intersection(set(test_ids))) for ids in ids_per_cls]
            end = evaluate(final, g, feats, lab, test_ids, a, b, cls_balance=True, ids_per_cls=ids_test)
            rest = evaluate(with_rows_from(final, models[t], a, b), g, feats, lab, test_ids, a, b,
                            cls_balance=True, ids_per_cls=ids_test)
            # checkpoint t on its own task must equal CGLB's diagonal entry: confirms checkpoint indexing
            diag = evaluate(models[t], g, feats, lab, test_ids, a, b, cls_balance=True, ids_per_cls=ids_test)
            max_dev = max(max_dev, abs(diag - mat[t, t] / 100.0))
            rec.setdefault("diag", []).append(diag)
            rec["end"].append(end)
            rec["restored"].append(rest)
            rec["cglb_reported"].append(mat[T - 1, t] / 100.0)
            max_dev = max(max_dev, abs(end - mat[T - 1, t] / 100.0))
            rec["norm_ratio"].append(rows_norm(lin_f, a, b) / max(rows_norm(out_linear(models[t]), a, b), 1e-12))
            rec["start_norm"].append(rows_norm(out_linear(models[t - 1]), a, b) if t > 0 else None)
            tr_idx = torch.as_tensor(list(train_ids), device=feats.device, dtype=torch.long)
            te_idx = torch.as_tensor(list(test_ids), device=feats.device, dtype=torch.long)
            for key, mdl in (("probe_end", models[t]), ("probe_final", final)):
                H = aggregated_inputs(mdl, g, feats)
                rec[key].append(None if H is None else
                                probe(H[tr_idx].float(), lab[tr_idx], H[te_idx].float(), lab[te_idx], b - a,
                                      seed=ite))
        old = range(T - 1)

        def mean_old(k):
            v = [rec[k][j] for j in old if rec[k][j] is not None]
            return float(np.mean(v)) if v else None

        summ = {k: mean_old(k) for k in ("end", "restored", "probe_end", "probe_final", "norm_ratio")}
        if summ["probe_final"] is not None:
            summ["head_erasure"] = summ["restored"] - summ["end"]
            summ["misfit"] = summ["probe_final"] - summ["restored"]
            summ["feature_loss"] = summ["probe_end"] - summ["probe_final"]
        rec["old_task_means"] = summ
        rec["max_abs_dev_from_cglb"] = max_dev
        # CGLB stores round(acc * 100, 2); allow a stray argmax flip from non-deterministic sparse aggregation
        rec["reproduces_cglb"] = bool(max_dev < 0.01)
        out["repeats"].append(rec)
        log(f"[decompose] {os.path.basename(te_path)} repeat {ite}: old tasks end {summ['end']:.3f} "
            f"restored {summ['restored']:.3f} probe_final {summ['probe_final'] if summ['probe_final'] is None else round(summ['probe_final'], 3)} "
            f"norm x{summ['norm_ratio']:.3f}  (reproduces CGLB: {rec['reproduces_cglb']}, max dev {max_dev:.4f})")
        del models, final
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result_path", required=True)
    ap.add_argument("--ncgl", required=True, help="<CGLB clone>/NCGL (for its model classes and evaluate)")
    ap.add_argument("--data_path", default=None, help="CGLB --data_path (default <ncgl>/data)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cpu", action="store_true",
                    help="evaluate on CPU (only if your CGLB clone was patched to run without CUDA)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    ncgl = os.path.abspath(os.path.expanduser(args.ncgl))
    data_path = os.path.abspath(os.path.expanduser(args.data_path or os.path.join(ncgl, "data")))
    rp = os.path.abspath(os.path.expanduser(args.result_path))
    sys.path.insert(0, ncgl)
    _legacy_dgl_aliases()
    from Backbones.utils import evaluate  # noqa: E402  (CGLB's own metric)
    status = 0
    for te in sorted(glob.glob(os.path.join(glob.escape(rp), "**", "te_*.pkl"), recursive=True)):
        if "tsk_IL" not in te:
            continue
        out_p = os.path.join(rp, "decomposition__" + os.path.basename(te)[:-4] + ".json")
        if os.path.exists(out_p) and not args.overwrite:
            print(f"[skip] {out_p}")
            continue
        try:
            res = decompose_file(te, rp, data_path, "cpu" if args.cpu else f"cuda:{args.gpu}", evaluate)
        except Exception as e:   # keep going over other files; report at the end
            print(f"[error] {te}: {e}")
            status = 1
            continue
        with open(out_p + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(out_p + ".tmp", out_p)
        if not all(r["reproduces_cglb"] for r in res["repeats"]):
            print(f"[warn] {te}: end-head accuracy does not reproduce CGLB's matrix; check data_path/models")
            status = 1
    sys.exit(status)


if __name__ == "__main__":
    main()
