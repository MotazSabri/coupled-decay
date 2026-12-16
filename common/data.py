"""GPU-resident datasets with deterministic, vectorised augmentation.

Why GPU-resident: CIFAR fits in GPU memory as uint8 (150 MB), so batches are sliced
and augmented on the device. This is several times faster than a DataLoader, removes the
Windows multiprocessing pitfalls of the original scripts, and makes every run bit-for-bit
reproducible from (seed) alone: shuffling and augmentation draw from seeded generators.

Datasets: cifar10, cifar100, svhn (far-OOD), and 'fake' (synthetic, learnable, for smoke tests).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "fake": ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
}

CIFAR10_ANIMALS = [2, 3, 4, 5, 6, 7]      # bird, cat, deer, dog, frog, horse
CIFAR10_VEHICLES = [0, 1, 8, 9]           # airplane, automobile, ship, truck
CIFAR10_HALF_A = [0, 1, 2, 3, 4]
CIFAR10_HALF_B = [5, 6, 7, 8, 9]


class ImageSet:
    """Images (uint8, NCHW) and labels held as tensors on one device."""

    def __init__(self, x, y, name, norm):
        assert x.dtype == torch.uint8 and x.dim() == 4
        self.x, self.y, self.name, self.norm = x, y.long(), name, norm

    def __len__(self):
        return self.y.numel()

    @property
    def device(self):
        return self.x.device

    def take(self, idx):
        idx = torch.as_tensor(idx, device=self.x.device, dtype=torch.long)
        return ImageSet(self.x[idx], self.y[idx], self.name, self.norm)

    def classes_subset(self, classes):
        """Keep only `classes` and remap labels to 0..len(classes)-1 in the given order."""
        classes = list(classes)
        lut = torch.full((int(self.y.max().item()) + 1,), -1, dtype=torch.long, device=self.y.device)
        for new, old in enumerate(classes):
            if old < lut.numel():
                lut[old] = new
        new_y = lut[self.y]
        keep = (new_y >= 0).nonzero(as_tuple=True)[0]
        return ImageSet(self.x[keep], new_y[keep], self.name, self.norm)

    def to(self, device):
        return ImageSet(self.x.to(device), self.y.to(device), self.name, self.norm)


# --------------------------------------------------------------------------- loading
def _fake(train: bool, n_classes: int, seed: int = 0, per_class=None, size=32):
    """Learnable synthetic images: a fixed random low-frequency template per class plus noise.
    The templates use a fixed generator so train and test share them."""
    g = torch.Generator().manual_seed(1234)
    low = torch.rand(n_classes, 3, 4, 4, generator=g)
    templates = F.interpolate(low, size=(size, size), mode="bilinear", align_corners=False)
    per_class = per_class or (40 if train else 16)
    gn = torch.Generator().manual_seed(seed + (0 if train else 99))
    xs, ys = [], []
    for c in range(n_classes):
        noise = torch.randn(per_class, 3, size, size, generator=gn) * 0.18
        xs.append((templates[c] + noise).clamp(0, 1))
        ys.append(torch.full((per_class,), c, dtype=torch.long))
    x = (torch.cat(xs) * 255).round().to(torch.uint8)
    return x, torch.cat(ys)


def _load_svhn(root, split):
    """Use manually downloaded {split}_32x32.mat from <root>/svhn/ or <root>/ if present (verified by
    torchvision's MD5 check, no network); otherwise try to download into <root>/svhn/."""
    import torchvision
    fname = f"{split}_32x32.mat"
    for d in (os.path.join(root, "svhn"), root):
        if os.path.exists(os.path.join(d, fname)):
            try:
                return torchvision.datasets.SVHN(d, split=split, download=False)
            except RuntimeError as e:
                raise RuntimeError(f"{os.path.join(d, fname)} exists but failed torchvision's integrity "
                                   f"check (corrupt or incomplete download?): {e}") from e
    d = os.path.join(root, "svhn")
    os.makedirs(d, exist_ok=True)
    try:
        return torchvision.datasets.SVHN(d, split=split, download=True)
    except Exception as e:
        raise RuntimeError(f"SVHN {split} split not found and download failed ({e}). Download "
                           f"http://ufldl.stanford.edu/housenumbers/{fname} manually into {d}/") from e


def load_dataset(name: str, root: str, train: bool, device) -> ImageSet:
    name = name.lower()
    if name.startswith("fake"):
        n_classes = 100 if name == "fake100" else 10
        x, y = _fake(train, n_classes)
        return ImageSet(x.to(device), y.to(device), name, STATS["fake"])
    import torchvision
    os.makedirs(root, exist_ok=True)
    if name in ("cifar10", "cifar100"):
        cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        ds = cls(root, train=train, download=True)
        x = torch.from_numpy(np.ascontiguousarray(ds.data)).permute(0, 3, 1, 2).contiguous()
        y = torch.as_tensor(ds.targets)
    elif name == "svhn":
        ds = _load_svhn(root, "train" if train else "test")
        x = torch.from_numpy(np.ascontiguousarray(ds.data))
        y = torch.as_tensor(ds.labels) % 10  # torchvision already maps digit '0' (label 10) to 0
    else:
        raise ValueError(f"unknown dataset {name}")
    return ImageSet(x.to(device), y.to(device), name, STATS[name])


def split_train_val(ds: ImageSet, val_frac: float = 0.1, seed: int = 12345):
    """Stratified split with a FIXED seed, so every run seed sees the same validation set."""
    g = torch.Generator().manual_seed(seed)
    y = ds.y.cpu()
    tr, va = [], []
    for c in torch.unique(y).tolist():
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=g)]
        k = int(round(val_frac * idx.numel()))
        va.append(idx[:k])
        tr.append(idx[k:])
    return ds.take(torch.cat(tr)), ds.take(torch.cat(va))


# --------------------------------------------------------------------------- batches
def _augment(x01: torch.Tensor, gen: torch.Generator, pad: int = 4):
    """Random crop with zero padding + horizontal flip (same as torchvision's CIFAR recipe)."""
    B, C, H, W = x01.shape
    dev = x01.device
    xp = F.pad(x01, (pad, pad, pad, pad))
    i = torch.randint(0, 2 * pad + 1, (B,), generator=gen).to(dev)
    j = torch.randint(0, 2 * pad + 1, (B,), generator=gen).to(dev)
    flip = (torch.rand(B, generator=gen) < 0.5).to(dev)
    rows = (i[:, None] + torch.arange(H, device=dev)[None, :])           # [B,H]
    cols = (j[:, None] + torch.arange(W, device=dev)[None, :])           # [B,W]
    b_idx = torch.arange(B, device=dev)[:, None, None, None]
    c_idx = torch.arange(C, device=dev)[None, :, None, None]
    out = xp[b_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def to_input(x_uint8, norm, gen=None, augment=False, resize=None):
    x = x_uint8.float().div_(255.0)
    if augment:
        x = _augment(x, gen)
    if resize is not None and x.shape[-1] != resize:
        x = F.interpolate(x, size=(resize, resize), mode="bicubic", align_corners=False).clamp_(0, 1)
    mean = torch.tensor(norm[0], device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(norm[1], device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


class Loader:
    """Iterates an ImageSet in batches. Shuffling/augmentation use a generator seeded once at
    construction, so the sequence of epochs is reproducible for a given seed."""

    def __init__(self, ds: ImageSet, batch_size: int, shuffle: bool, augment: bool,
                 seed: int = 0, resize=None, drop_last: bool = False, norm=None):
        self.ds, self.bs, self.shuffle, self.augment = ds, batch_size, shuffle, augment
        self.resize, self.drop_last = resize, drop_last
        self.norm = norm or ds.norm
        self.gen = torch.Generator().manual_seed(int(seed))

    def __len__(self):
        n = len(self.ds)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def __iter__(self):
        n = len(self.ds)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        order = order.to(self.ds.device)
        for k in range(len(self)):
            idx = order[k * self.bs:(k + 1) * self.bs]
            if idx.numel() == 0:
                break
            x = to_input(self.ds.x[idx], self.norm, self.gen, self.augment, self.resize)
            yield x, self.ds.y[idx]


# --------------------------------------------------------------------------- task configs
def make_task(dataset: str, task: str):
    """Return (dataset_name, phase1_classes, phase2_classes) for a named two-phase task."""
    if dataset in ("cifar10", "fake"):
        if task == "animals_to_vehicles":
            return CIFAR10_ANIMALS, CIFAR10_VEHICLES
        if task == "vehicles_to_animals":
            return CIFAR10_VEHICLES, CIFAR10_ANIMALS
        if task == "half_to_half":
            return CIFAR10_HALF_A, CIFAR10_HALF_B
    if dataset in ("cifar100", "fake100"):
        if task == "c100_20":
            return list(range(20)), list(range(20, 40))
        if task == "c100_50":
            return list(range(50)), list(range(50, 100))
    raise ValueError(f"unknown task {task} for {dataset}")
