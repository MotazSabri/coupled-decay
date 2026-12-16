"""Tests of the mechanism and measurement code. Run:  python -m pytest -q tests   (CPU, a few minutes)."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.data import Loader, load_dataset, make_task, split_train_val  # noqa: E402
from common.models import build_model  # noqa: E402

torch.manual_seed(0)


def test_data_pipeline_deterministic():
    ds = load_dataset("fake", "", True, "cpu")
    p1, _ = make_task("fake", "animals_to_vehicles")
    sub = ds.classes_subset(p1)
    assert set(sub.y.tolist()) == set(range(len(p1)))
    a = [x for x, _ in Loader(sub, 32, True, True, seed=5)]
    b = [x for x, _ in Loader(sub, 32, True, True, seed=5)]
    assert all(torch.equal(i, j) for i, j in zip(a, b))
    tr, va = split_train_val(sub, 0.1)
    assert len(tr) + len(va) == len(sub)


def test_real_dataset_conversion_paths(monkeypatch):
    """CIFAR/SVHN can't be downloaded in CI; check the array conversion with stand-in classes
    that have the same attributes and layouts as torchvision's."""
    import torchvision

    class FakeCIFAR:
        def __init__(self, root, train=True, download=True):
            n = 50 if train else 20
            self.data = np.random.default_rng(0).integers(0, 255, (n, 32, 32, 3), dtype=np.uint8)  # NHWC
            self.targets = list(np.arange(n) % 10)

    class FakeSVHN:
        def __init__(self, root, split="train", download=True):
            self.data = np.random.randint(0, 255, (30, 3, 32, 32), dtype=np.uint8)  # NCHW like torchvision
            self.labels = np.arange(30) % 10

    monkeypatch.setattr(torchvision.datasets, "CIFAR10", FakeCIFAR)
    monkeypatch.setattr(torchvision.datasets, "CIFAR100", FakeCIFAR)
    monkeypatch.setattr(torchvision.datasets, "SVHN", FakeSVHN)
    import tempfile
    root = tempfile.mkdtemp()
    for name in ("cifar10", "cifar100", "svhn"):
        ds = load_dataset(name, root, True, "cpu")
        assert ds.x.shape[1:] == (3, 32, 32) and ds.x.dtype == torch.uint8
        x, y = next(iter(Loader(ds, 8, True, True, seed=0)))
        assert x.shape == (8, 3, 32, 32) and torch.isfinite(x).all()
    ds = load_dataset("cifar10", root, True, "cpu")
    raw = FakeCIFAR(root)  # HWC -> CHW without scrambling pixels
    assert torch.equal(ds.x[3], torch.from_numpy(raw.data[3]).permute(2, 0, 1))


def test_spearman_small_n_is_exact():
    """scipy's t approximation gives p = 0 for a perfect 4-layer ranking; the exact value is 2/24."""
    from common.utils import spearman
    r = spearman([4, 3, 2, 1], [0, 1, 2, 3])
    assert r["p_method"] == "exact_permutation" and abs(r["p"] - 2 / 24) < 1e-12
    r = spearman([5, 4, 3, 1, 2], [0, 1, 2, 3, 4])
    assert abs(r["p"] - 10 / 120) < 1e-12


def test_head_erasure_mechanism():
    """Adam + coupled L2 shrinks old head rows that get a ZERO gradient (shared sliced head, or a
    separate head whose .grad is a zero tensor) but leaves a separate head with .grad=None untouched."""
    from common.models import SplitHead, to_separate_heads
    from common.train import make_optimizer

    def run(head):
        torch.manual_seed(0)
        m = build_model("layered", 10, width=0.25)
        if head != "shared":
            to_separate_heads(m, [6, 4])
            m.classifier.active = 1
            if head == "separate_zeros":
                for p in m.classifier.heads[0].parameters():
                    p.grad = torch.zeros_like(p)
        W0 = (m.classifier.heads[0].weight if isinstance(m.classifier, SplitHead) else m.classifier.weight[:6]).detach().clone()
        opt = make_optimizer("adam_l2", m.parameters(), 1e-2, 1e-2)
        for _ in range(30):
            opt.zero_grad(set_to_none=(head != "separate_zeros"))
            F.cross_entropy(m(torch.randn(8, 3, 32, 32))[:, 6:], torch.randint(0, 4, (8,))).backward()
            opt.step()
        W = m.classifier.heads[0].weight if isinstance(m.classifier, SplitHead) else m.classifier.weight[:6]
        return float(W.norm() / W0.norm())

    assert run("separate_none") == 1.0
    assert run("shared") < 0.9 and run("separate_zeros") < 0.9


def test_decay_adam_coupled_matches_torch_adam():
    from common.silence import DecayAdam
    torch.manual_seed(0)
    w0 = torch.randn(5, 4)
    a, b = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    oa = torch.optim.Adam([a], lr=1e-2, weight_decay=5e-3)
    ob = DecayAdam([b], lr=1e-2, lam=5e-3, mode="coupled")
    for t in range(30):
        g = torch.randn(5, 4) * (0.1 if t % 2 else 1e-4)
        for p, o in ((a, oa), (b, ob)):
            o.zero_grad()
            p.grad = g.clone()
            o.step()
    assert torch.allclose(a, b, atol=1e-7)
    assert ob.n_steps == 30 and ob.pop_silent_fraction() is not None


def test_silent_weights_erased_only_with_coupled_decay():
    """A weight with zero task gradient: coupled Adam shrinks it by ~lr per step; masked keeps it."""
    from common.silence import DecayAdam
    out = {}
    for mode in ("coupled", "masked", "silent_only", "none"):
        p = torch.nn.Parameter(torch.full((10,), 0.5))
        o = DecayAdam([p], lr=1e-2, lam=1e-4, mode=mode)
        for _ in range(40):
            o.zero_grad()
            p.grad = torch.zeros(10)
            o.step()
        out[mode] = float(p.abs().mean())
    assert out["coupled"] < 0.15 and out["silent_only"] < 0.15      # 0.5 - 40 * 0.01 = 0.1
    assert abs(out["masked"] - 0.5) < 1e-6 and abs(out["none"] - 0.5) < 1e-6


def test_fit_subset_covers_classes_of_class_sorted_task():
    """Regression: split_train_val groups by class; the probe/APS fit subset must not be a single-class prefix."""
    from common.data import ImageSet, split_train_val
    from experiments.e7_split_cifar100 import fit_subset
    y = torch.arange(2).repeat_interleave(5000)                     # 2 classes x 5000, like a CIFAR-10 task
    ds = ImageSet(torch.zeros(len(y), 3, 4, 4, dtype=torch.uint8), y, "toy", ((0, 0, 0), (1, 1, 1)))
    tr, _ = split_train_val(ds, 0.1)
    assert tr.y[:3000].unique().numel() == 1                       # the old prefix was single-class
    sub = fit_subset(tr, 3000, 0)
    counts = torch.bincount(sub.y, minlength=2)
    assert len(sub) == 3000 and counts.min() > 1200

