"""Run CGLB's NCGL train.py unmodified, optionally with its Adam replaced by AdamW (the fix the paper recommends).

Every CGLB baseline builds `torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)`.
With CGLB_OPT=adamw this script rebinds torch.optim.Adam to a subclass of torch.optim.AdamW with the same signature
before CGLB is imported, so `--weight-decay` becomes decoupled decay. Nothing in the CGLB clone is edited.

  CGLB_NCGL=~/CGLB/NCGL CGLB_OPT=adamw python cglb_opt_shim.py --dataset CoraFull-CL --method bare ... --weight-decay 0.05
  CGLB_OPT=adam (default) runs CGLB exactly as `python train.py ...` would.
  CGLB_OPT=adam_masked keeps coupled L2 but applies it only where the gradient is non-zero (silent elements untouched).

At exit it prints how many optimisers of each type were built, so the log shows that the swap took effect.
"""
import atexit
import collections
import os
import runpy
import sys

import torch

NCGL = os.path.abspath(os.path.expanduser(os.environ.get("CGLB_NCGL", os.getcwd())))
OPT = os.environ.get("CGLB_OPT", "adam").lower()
BUILT = collections.Counter()

if OPT not in ("adam", "adamw", "adam_masked"):
    sys.exit(f"CGLB_OPT must be adam, adamw or adam_masked, not {OPT!r}")

_Adam = torch.optim.Adam


class _CountingAdam(_Adam):
    def __init__(self, *a, **kw):
        BUILT[f"Adam(weight_decay={kw.get('weight_decay', 0)})"] += 1
        super().__init__(*a, **kw)


class _AdamAsAdamW(torch.optim.AdamW):
    """Same constructor as torch.optim.Adam; weight_decay is applied decoupled (AdamW)."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, **kw):
        BUILT[f"AdamW(weight_decay={weight_decay})"] += 1
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)


class _MaskedCoupledAdam(_Adam):
    """Adam + coupled L2, but the decay term is added only where the task gradient is non-zero. Elements that are
    silent for the current task (exactly zero gradient: inactive head rows, first-layer weights of input features
    absent from the task's nodes) are left as plain Adam would leave them. Tests whether the coupled-decay cost
    comes from erasing silent parameters."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, **kw):
        BUILT[f"MaskedCoupledAdam(weight_decay={weight_decay})"] += 1
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=0, amsgrad=amsgrad)
        for g in self.param_groups:
            g["masked_weight_decay"] = weight_decay

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            wd = g.get("masked_weight_decay", 0)
            if wd:
                for p in g["params"]:
                    if p.grad is not None:
                        p.grad.add_(p * (p.grad != 0), alpha=wd)
        super().step()
        return loss


torch.optim.Adam = {"adamw": _AdamAsAdamW, "adam_masked": _MaskedCoupledAdam}.get(OPT, _CountingAdam)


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


@atexit.register
def _report():
    print(f"[cglb_opt_shim] CGLB_OPT={OPT}; optimisers built: {dict(BUILT)}", flush=True)


if not os.path.exists(os.path.join(NCGL, "train.py")):
    sys.exit(f"[cglb_opt_shim] no train.py in {NCGL}; set CGLB_NCGL to <CGLB clone>/NCGL")
_legacy_dgl_aliases()
os.chdir(NCGL)
sys.path.insert(0, NCGL)
sys.argv = [os.path.join(NCGL, "train.py")] + sys.argv[1:]
print(f"[cglb_opt_shim] CGLB_OPT={OPT}  cwd={NCGL}  argv={' '.join(sys.argv[1:])}", flush=True)
runpy.run_path(sys.argv[0], run_name="__main__")
