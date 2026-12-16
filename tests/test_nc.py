"""Tests for the Neurocomputing-round code (E14, E16, CGLB tools, repro gate). CPU, < 1 min:
    python -m pytest -q tests/test_nc.py
"""
import os
import subprocess
import sys
import types

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "cglb"))

import decompose_cglb as dc  # noqa: E402
from experiments import e14_vit_cl as e14  # noqa: E402
from experiments.e16_kept_state_onset import measured_half_life, predicted_half_life, predicted_log_ratio  # noqa: E402


# --------------------------------------------------------------------------- E16: Appendix B formula
def _adam_zero_grad_half_life(w0, g_old, lam, eta=1e-3, b1=0.9, b2=0.999, t0=6000, eps=1e-8):
    m, v, w, t = 0.0, g_old ** 2 * (1 - b2 ** t0), w0, t0
    for s in range(1, 60000):
        t += 1
        g = lam * w
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        w -= eta * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if abs(w) <= 0.5 * abs(w0):
            return s
    return None


def test_half_life_formula_matches_exact_adam():
    for ratio in (30, 1000):
        lam, w0 = 1e-4, 0.05
        g = ratio * lam * w0
        s = _adam_zero_grad_half_life(w0, g, lam)
        p = predicted_half_life(1e-3, lam, g, 0.999)
        assert abs(s / p - 1) < 0.05, (ratio, s, p)
        assert abs(predicted_log_ratio(p, 1e-3, lam, g, 0.999) - np.log(0.5)) < 1e-6


def test_measured_half_life():
    traj = np.array([[1.0, 1.0], [0.8, 0.4], [0.45, 0.3]])
    assert measured_half_life(traj, np.array([0, 10, 20])) == [20.0, 10.0]
    assert measured_half_life(np.array([[1.0], [0.9]]), np.array([0, 5])) == [None]


# --------------------------------------------------------------------------- E14
def _args(**kw):
    a = dict(cpt=2, epochs=2, batch=16, lr=0.05, adam_lr=1e-2, opt_state="reset", replay_size=20, replay_batch=4,
             probe_n=40, mode="frozen")
    a.update(kw)
    return types.SimpleNamespace(**a)


def _feature_tasks(n_tasks=3, cpt=2, d=8, n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(n_tasks * cpt, d, generator=g) * 3
    Xs, ys = [], []
    for c in range(n_tasks * cpt):
        Xs.append(means[c] + torch.randn(n, d, generator=g))
        ys.append(torch.full((n,), c))
    X, y = torch.cat(Xs), torch.cat(ys)
    return e14.build_tasks(X, y, X.clone(), y.clone(), n_tasks, cpt)


def test_build_tasks_labels_and_split():
    tasks = _feature_tasks()
    for t in tasks:
        assert set(t["train"].y.tolist()) == {0, 1} and set(t["test"].y.tolist()) == {0, 1}
        assert len(t["val"]) == 12 and len(t["train"]) == 108      # 10% of 60 per class, 2 classes


def test_frozen_no_decay_has_no_forgetting_and_coupled_erases():
    """Frozen features + reset state + zero gradients on inactive rows: plain Adam leaves old rows exactly as they
    were (restored == end head), coupled L2 erases them (norm ratio << 1, restored > end)."""
    tasks = _feature_tasks()
    out = {}
    for spec in ("adam:0", "adam_l2:1e-3", "adamw:0.05"):
        torch.manual_seed(0)
        bk = e14.FrozenBackend(8, 6, torch.device("cpu"))
        out[spec] = e14.run(bk, tasks, _args(epochs=5), 0, spec, "shared", "uniform", "task", torch.device("cpu"))
    a = out["adam:0"]
    assert a["old_head_norm_ratio"][:-1] == [1.0, 1.0]
    assert a["restored_head_acc"] == a["task_il_accuracy_matrix"][-1]
    c = out["adam_l2:1e-3"]
    assert max(c["old_head_norm_ratio"][:-1]) < 0.5
    assert c["row_norm_at_task_start"][2] < 0.5              # future rows pre-erased before their task
    assert c["final_avg_restored"] > c["final_avg_acc"]
    assert min(out["adamw:0.05"]["old_head_norm_ratio"][:-1]) > 0.95


def test_shared_reinit_and_class_setting_and_keep_run():
    tasks = _feature_tasks()
    bk = e14.FrozenBackend(8, 6, torch.device("cpu"))
    r = e14.run(bk, tasks, _args(opt_state="keep"), 1, "adam_l2:1e-4", "shared_reinit", "er", "class",
                torch.device("cpu"))
    assert len(r["accuracy_matrix"]) == 3 and r["accuracy_matrix"] == r["class_il_accuracy_matrix"]
    assert 0.0 <= r["recency_share"] <= 1.0


def test_eval_from_feats_matches_direct_logits():
    torch.manual_seed(0)
    f = [torch.randn(10, 4), torch.randn(7, 4)]
    ys = [torch.randint(0, 2, (10,)), torch.randint(0, 2, (7,))]
    W, b = torch.randn(4, 4), torch.randn(4)
    til, cil, rec = e14.eval_from_feats(f, ys, W, b, 1, 2)
    lo = f[1] @ W.T + b
    assert abs(til[1] - float((lo[:, 2:4].argmax(1) == ys[1]).float().mean())) < 1e-9
    assert abs(cil[1] - float((lo.argmax(1) == ys[1] + 2).float().mean())) < 1e-9


def test_vit_head_input_feature_gives_the_logits():
    """FinetuneBackend.feats() returns the head's input, so head(feats) == the model's logits."""
    from common.models import TimmViT
    m = TimmViT(6, model_name="vit_tiny_patch16_224", pretrained=False, img_size=32, patch_size=8).eval()
    x = torch.randn(3, 3, 32, 32)
    lo, f = m.forward_features(x)
    assert torch.allclose(m.head(f[m.LAYERS[-1]]), lo, atol=1e-5)
    assert torch.allclose(m.vit(x), lo, atol=1e-5)


def test_reservoir_keeps_capacity_and_dtype():
    r = e14.Reservoir(5, 0)
    r.add(torch.arange(12, dtype=torch.uint8).view(12, 1), torch.arange(12), 0)
    assert r.n_seen == 12 and r.X.dtype == torch.uint8 and r.X.shape[0] == 5
    x, y, t = r.sample(3, torch.Generator().manual_seed(0))
    assert x.shape == (3, 1) and (t == 0).all()


# --------------------------------------------------------------------------- CGLB decomposition helpers
class _FakeLayer(nn.Module):
    """Stands in for CGLB's GCNLayer: linear map then a fixed (linear) aggregation."""

    def __init__(self, din, dout):
        super().__init__()
        self.linear = nn.Linear(din, dout, bias=False)

    def forward(self, g, h):
        return g @ self.linear(h), []


_FakeLayer.__name__ = "GCNLayer"


class _FakeGCN(nn.Module):
    def __init__(self, d, h, c):
        super().__init__()
        self.gat_layers = nn.ModuleList([_FakeLayer(d, h), _FakeLayer(h, c)])

    def forward(self, g, x):
        h, _ = self.gat_layers[0](g, x)
        return self.gat_layers[-1](g, torch.relu(h))


def test_cglb_row_restoration_and_aggregated_inputs():
    torch.manual_seed(0)
    A = torch.rand(5, 5)
    x = torch.randn(5, 3)
    m_t, m_T = _FakeGCN(3, 4, 6), _FakeGCN(3, 4, 6)
    r = dc.with_rows_from(m_T, m_t, 2, 4)
    W = dc.out_linear(r).weight
    assert torch.equal(W[2:4], dc.out_linear(m_t).weight[2:4]) and torch.equal(W[:2], dc.out_linear(m_T).weight[:2])
    assert not torch.equal(dc.out_linear(m_T).weight[2:4], W[2:4])     # the original is untouched
    H = dc.aggregated_inputs(m_T, A, x)
    logits, _ = m_T(A, x)
    assert torch.allclose(H @ dc.out_linear(m_T).weight.T, logits, atol=1e-5)
    assert abs(dc.rows_norm(dc.out_linear(m_T), 0, 6) - float(dc.out_linear(m_T).weight.norm())) < 1e-6


def test_cglb_probe_and_balanced_acc():
    g = torch.Generator().manual_seed(0)
    X = torch.cat([torch.randn(40, 3, generator=g) + 4, torch.randn(10, 3, generator=g) - 4])
    y = torch.cat([torch.zeros(40, dtype=torch.long), torch.ones(10, dtype=torch.long)])
    assert dc.probe(X, y, X, y, 2) == 1.0
    assert dc.balanced_acc(torch.zeros(50, dtype=torch.long), y, [0, 1]) == 0.5


def test_cglb_file_layout(tmp_path):
    sub = tmp_path / "no_inter_task_edges" / "tsk_IL" / "train_ratio_0.6"
    (sub / "val_models").mkdir(parents=True)
    cfg = "CoraFull-CL_2_bare_[None]_GCN_{h_dims_[256]}_True_True_200_1"
    te = sub / f"te_{cfg}.pkl"
    te.write_bytes(b"")
    for c in ("[2, 3]", "[0, 1]", "[10, 11]"):
        (sub / "val_models" / f"val_{cfg}_0_{c}.pkl").write_bytes(b"")
    (sub / "val_models" / f"val_{cfg}_1_[0, 1].pkl").write_bytes(b"")
    files = dc.model_files(str(tmp_path), str(te), 0)
    assert [dc.task_cls_of(f) for f in files] == ["[0, 1]", "[2, 3]", "[10, 11]"]
    assert dc.parse_te(str(te)) == ("CoraFull-CL", 2, "bare")


def test_cglb_opt_shim_swaps_adam(tmp_path):
    (tmp_path / "train.py").write_text(
        "import torch, sys\n"
        "p = [torch.nn.Parameter(torch.ones(2))]\n"
        "o = torch.optim.Adam(p, lr=0.1, weight_decay=0.5)\n"
        "print('TYPE', type(o).__mro__[1].__name__, o.param_groups[0]['weight_decay'], sys.argv[1:])\n")
    shim = os.path.join(ROOT, "tools", "cglb", "cglb_opt_shim.py")
    for opt, want in (("adamw", "AdamW"), ("adam", "Adam")):
        env = dict(os.environ, CGLB_NCGL=str(tmp_path), CGLB_OPT=opt)
        out = subprocess.run([sys.executable, shim, "--x", "1"], env=env, capture_output=True, text=True).stdout
        assert f"TYPE {want} 0.5 ['--x', '1']" in out, out
        assert "optimisers built" in out


def test_repro_gate_compare():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import repro_gate
    a = {"accuracy_matrix": [[0.5], [0.4, 0.6]], "final_avg_acc": 0.5}
    assert repro_gate.compare(a, dict(a)) == []
    b = {"accuracy_matrix": [[0.5], [0.4, 0.7]], "final_avg_acc": 0.55}
    d = repro_gate.compare(a, b)
    assert len(d) == 2 and d[0].startswith("accuracy_matrix: max |diff|")


def test_cglb_rebuild_from_state_dict(tmp_path):
    """CGLB's .pt fallback: rebuild a GCN from its state dict and load it strictly."""
    class _GCN(nn.Module):
        def __init__(self, args):
            super().__init__()
            dims = [args.d_data] + args.GCN_args["h_dims"] + [args.n_cls]
            self.gat_layers = nn.ModuleList([_FakeLayer(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
    gnns = types.SimpleNamespace(GCN=_GCN, GIN=None)
    src = _FakeGCN(7, 5, 4)
    m = dc.rebuild_from_state_dict(src.state_dict(), "GCN", gnns)
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), src.state_dict().values()))
    assert dc.backbone_of("val_CoraFull-CL_2_bare_[None]_GCN_{'h_dims': [256]}_True_True_200_1_0_[0, 1].pt") == "GCN"
    sub = tmp_path / "x" / "val_models"
    sub.mkdir(parents=True)
    cfg = "CoraFull-CL_2_bare_[None]_GCN_x_200_1"
    te = tmp_path / "x" / f"te_{cfg}.pkl"
    te.write_bytes(b"")
    for c in ("[0, 1]", "[2, 3]"):
        (sub / f"val_{cfg}_0_{c}.pt").write_bytes(b"")
    (sub / f"val_{cfg}_0_[0, 1].pkl").write_bytes(b"")
    files = dc.model_files(str(tmp_path), str(te), 0)
    assert [os.path.basename(f).split("_0_")[-1] for f in files] == ["[0, 1].pkl", "[2, 3].pt"]


def test_cglb_opt_shim_masked_decay(tmp_path):
    """adam_masked: coupled decay only where the gradient is non-zero; zero-gradient elements do not move."""
    (tmp_path / "train.py").write_text(
        "import torch\n"
        "p = torch.nn.Parameter(torch.ones(4))\n"
        "o = torch.optim.Adam([p], lr=0.1, weight_decay=0.5)\n"
        "p.grad = torch.tensor([1., 0., 1., 0.])\n"
        "o.step()\n"
        "print('P', [round(x, 4) for x in p.tolist()])\n")
    shim = os.path.join(ROOT, "tools", "cglb", "cglb_opt_shim.py")
    out = {}
    for opt in ("adam_masked", "adam"):
        env = dict(os.environ, CGLB_NCGL=str(tmp_path), CGLB_OPT=opt)
        out[opt] = subprocess.run([sys.executable, shim], env=env, capture_output=True, text=True).stdout
    assert "P [0.9, 1.0, 0.9, 1.0]" in out["adam_masked"], out["adam_masked"]
    assert "P [0.9, 0.9, 0.9, 0.9]" in out["adam"], out["adam"]      # coupled decay moves silent elements too


def test_legacy_dgl_alias_survives_function_shadowing(tmp_path):
    """DGL 2.x's __init__ imports a function `heterograph` that shadows the submodule dgl.heterograph. The alias must
    land on the module pickle uses (sys.modules['dgl.heterograph']), not on that function."""
    pkg = tmp_path / "dgl"
    pkg.mkdir()
    (pkg / "heterograph.py").write_text("class DGLGraph:\n    pass\n")
    (pkg / "convert.py").write_text("def heterograph(*a):\n    return None\n")
    (pkg / "__init__.py").write_text("from .heterograph import DGLGraph\nfrom .convert import heterograph\n")
    script = (
        "import pickle, sys, importlib\n"
        "sys.path.insert(0, %r)\n"
        "import dgl\n"
        "mod = importlib.import_module('dgl.heterograph')\n"
        "class DGLHeteroGraph: pass\n"
        "DGLHeteroGraph.__module__ = 'dgl.heterograph'\n"
        "mod.DGLHeteroGraph = DGLHeteroGraph\n"
        "blob = pickle.dumps(DGLHeteroGraph())\n"
        "del mod.DGLHeteroGraph\n"
        "assert not hasattr(mod, 'DGLHeteroGraph')\n"
        "assert callable(dgl.heterograph) and not hasattr(dgl.heterograph, 'DGLGraph')  # shadowed, as in DGL 2.x\n"
        "sys.path.insert(0, %r)\n"
        "import decompose_cglb, compare_task_graphs\n"
        "for fn in (decompose_cglb._legacy_dgl_aliases, compare_task_graphs.legacy_aliases):\n"
        "    if hasattr(mod, 'DGLHeteroGraph'): del mod.DGLHeteroGraph\n"
        "    fn()\n"
        "    obj = pickle.loads(blob)\n"
        "    assert type(obj).__name__ == 'DGLGraph', type(obj)\n"
        "print('OK')\n") % (str(tmp_path), os.path.join(ROOT, "tools", "cglb"))
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert "OK" in r.stdout, r.stdout + r.stderr
    # the wrapper must apply it before CGLB runs: a fake train.py unpickles the same kind of blob
    (tmp_path / "train.py").write_text(
        "import pickle, importlib\n"
        "mod = importlib.import_module('dgl.heterograph')\n"
        "print('ALIAS', hasattr(mod, 'DGLHeteroGraph'))\n")
    env = dict(os.environ, CGLB_NCGL=str(tmp_path), PYTHONPATH=str(tmp_path))
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "cglb", "cglb_opt_shim.py")], env=env,
                         capture_output=True, text=True).stdout
    assert "ALIAS True" in out, out
