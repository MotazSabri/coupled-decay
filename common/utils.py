"""Seeding, device, timing, JSON I/O and statistics helpers shared by all experiments."""
import json
import math
import os
import random
import time
from contextlib import contextmanager

import numpy as np
import torch
from scipy import stats


# --------------------------------------------------------------------------- seeding / device
def set_seed(seed: int, deterministic: bool = True):
    """Seed python, numpy and torch (CPU + all GPUs)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


@contextmanager
def timer(store: dict, key: str):
    """Accumulate wall time (seconds) into store[key]; synchronises CUDA for accuracy."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        store[key] = store.get(key, 0.0) + time.perf_counter() - t0


# --------------------------------------------------------------------------- JSON
def _to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _to_jsonable(o.tolist())
    if isinstance(o, torch.Tensor):
        return _to_jsonable(o.detach().cpu().tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


CODE_VERSION = "1.0"   # bump when a change to the code can change results


def environment():
    """Software and hardware a result was produced with; stored in every result file under "env"."""
    env = {"code_version": CODE_VERSION, "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "cudnn_deterministic": torch.backends.cudnn.deterministic,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    return env


def save_json(obj, path: str):
    """Atomic write: a crash never leaves a half-written result file. Result dicts get an "env" stamp."""
    if isinstance(obj, dict) and "env" not in obj:
        obj = {**obj, "env": environment()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_to_jsonable(obj), f, indent=1)
    os.replace(tmp, path)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def result_path(out_dir: str, exp: str, *parts) -> str:
    name = "__".join(str(p) for p in parts) + ".json"
    return os.path.join(out_dir, exp, name)


def already_done(path: str, overwrite: bool) -> bool:
    if os.path.exists(path) and not overwrite:
        print(f"  [skip] {path} exists (use --overwrite to rerun)")
        return True
    return False


# --------------------------------------------------------------------------- statistics
def mean_std(v):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


def paired_stats(a, b):
    """Paired comparison of a vs b over seeds (a - b). Returns effect sizes, tests and the
    paired-design sample size needed for 80% power at alpha=0.05 (two-sided) for
    delta=0.02 and delta=0.05, computed from the observed SD of the differences."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = d.size
    out = {"n": int(n), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
           "mean_diff": float(d.mean()), "wins_a": int((d > 0).sum()),
           "ties": int((d == 0).sum())}
    if n < 2:
        return out
    sd = float(d.std(ddof=1))
    out["sd_diff"] = sd
    out["sem_diff"] = sd / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    out["ci95_diff"] = [float(d.mean() - tcrit * sd / math.sqrt(n)),
                        float(d.mean() + tcrit * sd / math.sqrt(n))]
    if sd > 0:
        out["cohens_dz"] = float(d.mean() / sd)
        t = stats.ttest_rel(a, b)
        out["t"] = float(t.statistic)
        out["p_two_sided"] = float(t.pvalue)
        try:
            w = stats.wilcoxon(d)
            out["wilcoxon_p"] = float(w.pvalue)
        except ValueError:
            out["wilcoxon_p"] = None
        z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
        for delta in (0.02, 0.05):
            out[f"n_for_80pct_power_delta{delta}"] = int(math.ceil((z * sd / delta) ** 2))
    return out


def _exact_spearman_p(x, y):
    """Two-sided permutation p-value for Spearman rho (all n! orderings). scipy's spearmanr uses a
    t approximation that is badly anti-conservative at the sizes used here: four layers with a
    perfect ranking give p = 0.0 from scipy but exactly 2/24 = 0.083; five layers at rho = 0.9 give
    0.037 from scipy but exactly 0.083."""
    import itertools
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    obs = abs(float(rx @ ry) / denom)
    perms = np.array(list(itertools.permutations(ry)))
    vals = np.abs(perms @ rx) / denom
    return float((vals >= obs - 1e-12).mean())


def spearman(x, y, exact_max_n=9):
    """Spearman rho with an exact permutation p-value when n <= exact_max_n (p_method says which)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return {"rho": None, "p": None, "n": int(x.size)}
    r = stats.spearmanr(x, y)
    if x.size <= exact_max_n:
        return {"rho": float(r.statistic), "p": _exact_spearman_p(x, y), "n": int(x.size),
                "p_method": "exact_permutation"}
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(x.size), "p_method": "t_approx"}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a dict name -> p."""
    items = [(k, p) for k, p in pvals.items() if p is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj
