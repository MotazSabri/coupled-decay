"""Feature extraction, APS and baseline detectors, and evaluation metrics.

All scorers follow one convention: HIGHER score = more in-distribution / more confident.

Fixes relative to the original scripts:
  * PCA/means/covariances are fit on the FULL Phase-1 training set WITHOUT augmentation
    (originals: 100 augmented mini-batches).
  * Every metric uses ALL test samples (originals truncated ID and OOD to equal length and
    scored only the first 30-40 batches).
  * Mahalanobis is reported both as in the paper (tied covariance + 1e-4 I) and with
    Ledoit-Wolf shrinkage, which directly tests the paper's 'covariance estimation' account.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


# --------------------------------------------------------------------------- extraction
@torch.no_grad()
def extract(model, loader, head_slice=None, layers=None):
    """Return dict(feats={layer: float32 CPU tensor [N, D]}, logits=[N, C], y=[N])."""
    was = model.training
    model.eval()
    if hasattr(model, "set_record"):
        model.set_record(False)
    feats, logits, ys = {}, [], []
    for x, y in loader:
        lo, f = model.forward_features(x)
        if head_slice is not None:
            lo = lo[:, head_slice[0]:head_slice[1]]
        logits.append(lo.float().cpu())
        ys.append(y.cpu())
        for l, v in f.items():
            if layers is None or l in layers:
                feats.setdefault(l, []).append(v.float().cpu())
    model.train(was)
    if hasattr(model, "set_record"):
        model.set_record(True)
    return {"feats": {l: torch.cat(v) for l, v in feats.items()},
            "logits": torch.cat(logits), "y": torch.cat(ys)}


# --------------------------------------------------------------------------- scorers
def _top_eig(X, K):
    """Top-K principal directions (rows) of centred X via the D x D covariance."""
    C = X.T @ X / max(X.shape[0] - 1, 1)
    evals, evecs = torch.linalg.eigh(C.double())
    order = torch.argsort(evals, descending=True)[:K]
    return evecs[:, order].T.float(), evals[order].float()


class APS:
    def __init__(self, K=32):
        self.K = K

    def fit(self, X, y=None):
        """K may be an int or a string 'ev<p>' (e.g. 'ev90'): the smallest K whose principal
        components explain p% of training variance -- a label-free way to choose K."""
        self.mu = X.mean(0)
        self.total_var = float((X - self.mu).pow(2).sum(1).mean())
        self.constant = self.total_var < 1e-10      # e.g. a CLS token before any block
        if isinstance(self.K, str) and self.K.startswith("ev"):
            frac = float(self.K[2:]) / 100.0
            V, ev = _top_eig(X - self.mu, min(X.shape[1], X.shape[0]))
            cum = torch.cumsum(ev.clamp_min(0), 0) / ev.clamp_min(0).sum().clamp_min(1e-12)
            k = int((cum < frac).sum().item()) + 1
            self.V = V[:k]
        else:
            k = min(self.K, X.shape[1], X.shape[0])
            self.V, _ = _top_eig(X - self.mu, k)
        return self

    @property
    def degenerate(self):
        """K >= feature dimension: the subspace is the whole space and APS == 1 for every input.
        (LayeredNet block0 has d = 32, so the paper's K = 32 makes block0 degenerate; any
        AUROC away from 0.5 there comes from float rounding, not signal.)"""
        return self.V.shape[0] >= self.mu.shape[0] or getattr(self, "constant", False)

    def score(self, X):
        if self.degenerate:
            return torch.ones(X.shape[0]).numpy()
        d = X - self.mu
        return ((d @ self.V.T).pow(2).sum(1) / (d.pow(2).sum(1) + 1e-10)).numpy()


class Mahalanobis:
    """Lee et al. 2018 tied-covariance class-conditional Gaussian; score = -min_c distance."""

    def __init__(self, shrinkage="paper"):
        self.shrinkage = shrinkage

    def fit(self, X, y):
        Xn = X.double().numpy()
        yn = y.numpy()
        classes = np.unique(yn)
        self.means = np.stack([Xn[yn == c].mean(0) for c in classes])
        R = Xn - self.means[np.searchsorted(classes, yn)]
        D = Xn.shape[1]
        if self.shrinkage == "ledoit_wolf":
            from sklearn.covariance import ledoit_wolf
            cov, _ = ledoit_wolf(R, assume_centered=True)
        else:
            cov = R.T @ R / len(R) + 1e-4 * np.eye(D)
        self.P = torch.from_numpy(np.linalg.pinv(cov, hermitian=True))
        self.M = torch.from_numpy(self.means)
        self.mPm = ((self.M @ self.P) * self.M).sum(1)          # [C]
        return self

    def score(self, X, chunk=4096):
        """-min_c (x-mu_c)^T P (x-mu_c), expanded so cost is O(N D^2 + N D C)."""
        out = []
        for i in range(0, X.shape[0], chunk):
            x = X[i:i + chunk].double()
            xP = x @ self.P
            q = (xP * x).sum(1, keepdim=True)                  # [n,1]
            d = q - 2 * (xP @ self.M.T) + self.mPm[None, :]    # [n,C]
            out.append(-d.min(1).values)
        return torch.cat(out).numpy()


class KNN:
    """Sun et al. 2022: negative distance to the k-th nearest normalised training feature."""

    def __init__(self, k=50, bank=20000, seed=0):
        self.k, self.bank, self.seed = k, bank, seed

    def fit(self, X, y=None):
        g = torch.Generator().manual_seed(self.seed)
        if X.shape[0] > self.bank:
            X = X[torch.randperm(X.shape[0], generator=g)[:self.bank]]
        self.B = F.normalize(X, dim=1)
        return self

    def score(self, X, chunk=2048):
        Q = F.normalize(X, dim=1)
        k = min(self.k, self.B.shape[0])
        out = []
        for i in range(0, Q.shape[0], chunk):
            d = torch.cdist(Q[i:i + chunk], self.B)
            out.append(-d.kthvalue(k, dim=1).values)
        return torch.cat(out).numpy()


class ViM:
    """Wang et al. 2022, applied at the deepest layer with the Phase-1 head slice."""

    def __init__(self, W, b):
        self.W, self.b = W.float().cpu(), b.float().cpu()

    def fit(self, X, y=None, train_logits=None):
        D = X.shape[1]
        dim = 1000 if D >= 2048 else (512 if D >= 768 else max(1, D // 2))
        self.u = -(torch.linalg.pinv(self.W) @ self.b)
        Xc = X - self.u
        C = Xc.T @ Xc / Xc.shape[0]
        evals, evecs = torch.linalg.eigh(C.double())
        order = torch.argsort(evals, descending=True)
        self.NS = evecs[:, order[dim:]].float()
        vlog = (Xc @ self.NS).norm(dim=1)
        if train_logits is None:
            train_logits = X @ self.W.T + self.b
        self.alpha = float(train_logits.max(1).values.mean() / vlog.mean().clamp_min(1e-10))
        return self

    def score(self, X, logits):
        v = ((X - self.u) @ self.NS).norm(dim=1) * self.alpha
        return (torch.logsumexp(logits, 1) - v).numpy()


def output_scores(logits):
    return {"msp": logits.softmax(1).max(1).values.numpy(),
            "maxlogit": logits.max(1).values.numpy(),
            "energy": torch.logsumexp(logits, 1).numpy()}


# --------------------------------------------------------------------------- metrics
def auroc(pos_scores, neg_scores):
    """AUROC with ID / correct as the positive class. Uses all samples."""
    s = np.concatenate([pos_scores, neg_scores])
    lab = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    if len(pos_scores) == 0 or len(neg_scores) == 0 or not np.isfinite(s).all():
        return None
    return float(roc_auc_score(lab, s))


def fpr_at_95tpr(id_scores, ood_scores):
    thr = np.percentile(id_scores, 5)  # 95% of ID scores are >= thr
    return float((ood_scores >= thr).mean())


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better)."""
    order = np.argsort(-conf)
    err = 1 - np.asarray(correct, dtype=float)[order]
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(risk.mean())


def bootstrap_auroc(pos, neg, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        p = pos[rng.integers(0, len(pos), len(pos))]
        q = neg[rng.integers(0, len(neg), len(neg))]
        vals.append(auroc(p, q))
    vals = [v for v in vals if v is not None]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def correctness_metrics(score, correct):
    from scipy import stats
    correct = np.asarray(correct, dtype=int)
    out = {"auroc_correct": auroc(score[correct == 1], score[correct == 0]),
           "aurc": aurc(score, correct)}
    if correct.min() != correct.max() and np.ptp(score) > 0:  # constant score (degenerate APS): rho undefined
        r = stats.spearmanr(score, correct)
        out["rho"], out["rho_p"] = float(r.statistic), float(r.pvalue)
    return out


def combined_correctness_auroc(feature_cols, correct, seed=0):
    """5-fold CV logistic regression on several scores -> AUROC for predicting correctness.
    Tests whether APS adds information beyond confidence."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    X = np.column_stack(feature_cols)
    y = np.asarray(correct, dtype=int)
    if y.min() == y.max() or np.bincount(y).min() < 5:
        return None
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        pred[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return auroc(pred[y == 1], pred[y == 0])


# --------------------------------------------------------------------------- representation tools
class _TorchProbe:
    def __init__(self, mu, sd, W, b):
        self.mu, self.sd, self.W, self.b = mu, sd, W, b

    def predict(self, X):
        dev = self.W.device
        Z = (X.to(dev).float() - self.mu) / self.sd
        return (Z @ self.W.T + self.b).argmax(1).cpu()


def linear_probe(train_X, train_y, test_X, test_y, max_train=10000, seed=0, l2=1e-4, iters=300):
    """Multinomial logistic-regression probe (standardised features, L2, full-batch L-BFGS on GPU
    when available). Fit on training features, scored on held-out test features (the original
    probes were fit and scored on the same split)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(seed)
    X, y = train_X, train_y
    if len(y) > max_train:
        idx = torch.randperm(len(y), generator=g)[:max_train]
        X, y = X[idx], y[idx]
    X, y = X.to(dev).float(), y.to(dev).long()
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    C = int(max(int(y.max()), int(test_y.max())) + 1)
    torch.manual_seed(seed)
    W = torch.zeros(C, Z.shape[1], device=dev, requires_grad=True)
    b = torch.zeros(C, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Z @ W.T + b, y) + 0.5 * l2 * W.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    probe = _TorchProbe(mu, sd, W.detach(), b.detach())
    return apply_probe(probe, test_X, test_y), probe


def apply_probe(probe, X, y):
    return float((probe.predict(X) == y.cpu()).float().mean())


def linear_cka(X, Y):
    X = X.double() - X.double().mean(0)
    Y = Y.double() - Y.double().mean(0)
    num = (Y.T @ X).norm() ** 2
    den = (X.T @ X).norm() * (Y.T @ Y).norm()
    return float(num / den) if den > 0 else None


# --------------------------------------------------------------------------- full per-layer suite
def evaluate_detectors(fit, id_test, ood_sets, layers, K=32, head_W=None, head_b=None,
                       methods=("aps", "maha", "maha_lw", "knn"), n_boot=0, seed=0):
    """Fit every detector on Phase-1 training features and score ID test + each OOD set.

    fit / id_test / ood_sets[name] are outputs of `extract` (logits already head-sliced).
    Returns {layer: {method: {...metrics}}} plus an 'output' entry for logit-based scores and
    'vim' at the deepest layer when the head is given."""
    correct = (id_test["logits"].argmax(1) == id_test["y"]).numpy().astype(int)
    res = {"acc_id": float(correct.mean())}
    deepest = layers[-1]

    def summarise(id_s, ood_s_by_name):
        out = correctness_metrics(id_s, correct)
        out["mean_id"] = float(np.mean(id_s))
        for name, os_ in ood_s_by_name.items():
            out[f"auroc_ood_{name}"] = auroc(id_s, os_)
            out[f"fpr95_{name}"] = fpr_at_95tpr(id_s, os_)
            out[f"mean_ood_{name}"] = float(np.mean(os_))
            if n_boot:
                out[f"auroc_ood_{name}_ci95"] = bootstrap_auroc(id_s, os_, n_boot, seed)
        if n_boot:
            out["auroc_correct_ci95"] = bootstrap_auroc(id_s[correct == 1], id_s[correct == 0], n_boot, seed)
        return out

    per_layer = {}
    for l in layers:
        Xtr, ytr = fit["feats"][l], fit["y"]
        per_layer[l] = {}
        for m in methods:
            if m == "aps":
                sc = APS(K).fit(Xtr)
            elif m == "maha":
                sc = Mahalanobis("paper").fit(Xtr, ytr)
            elif m == "maha_lw":
                sc = Mahalanobis("ledoit_wolf").fit(Xtr, ytr)
            elif m == "knn":
                sc = KNN(seed=seed).fit(Xtr)
            else:
                raise ValueError(m)
            id_s = sc.score(id_test["feats"][l])
            ood_s = {n: sc.score(o["feats"][l]) for n, o in ood_sets.items()}
            per_layer[l][m] = summarise(id_s, ood_s)
            if m == "aps":
                per_layer[l][m]["_scores_id"] = id_s  # kept in memory for combos; stripped later
    res["layers"] = per_layer

    outs = {}
    id_o = output_scores(id_test["logits"])
    ood_o = {n: output_scores(o["logits"]) for n, o in ood_sets.items()}
    for k in id_o:
        outs[k] = summarise(id_o[k], {n: v[k] for n, v in ood_o.items()})
    if head_W is not None:
        vim = ViM(head_W, head_b).fit(fit["feats"][deepest], train_logits=fit["logits"])
        outs["vim"] = summarise(vim.score(id_test["feats"][deepest], id_test["logits"]),
                                {n: vim.score(o["feats"][deepest], o["logits"]) for n, o in ood_sets.items()})
    res["output"] = outs

    aps_deep = per_layer[deepest]["aps"]["_scores_id"]
    res["complementarity"] = {
        "msp_alone_cv": combined_correctness_auroc([id_o["msp"]], correct, seed),
        "msp_plus_aps_deepest_cv": combined_correctness_auroc([id_o["msp"], aps_deep], correct, seed),
        "aps_deepest_alone_cv": combined_correctness_auroc([aps_deep], correct, seed),
    }
    for l in layers:
        per_layer[l]["aps"].pop("_scores_id", None)
    return res
