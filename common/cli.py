"""Shared command-line options and the two-phase setup used by several experiments."""
import argparse
import os
import sys

import torch

from .data import ImageSet, Loader, load_dataset, make_task, split_train_val
from .utils import device_info, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--overwrite", action="store_true", help="rerun even if the result file exists")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny synthetic run that exercises every code path in ~1 min on CPU")
    ap.add_argument("--deterministic", action="store_true",
                    help="torch.use_deterministic_algorithms (warn_only) + CUBLAS workspace config, for runs that "
                         "must reproduce bit-for-bit across sessions on the same machine and software")
    return ap


def finish_args(args):
    if getattr(args, "deterministic", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before the first cuBLAS call
        import torch
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    args.device = get_device(args.device)
    if args.smoke:
        args.seeds = args.seeds[:2]
        args.out = os.path.join(ROOT, "results_smoke")
    print(f"[env] {device_info(args.device)} deterministic={getattr(args, 'deterministic', False)}  "
          f"argv={' '.join(sys.argv[1:])}", flush=True)
    return args


def dataset_for(name, smoke):
    if smoke:
        return "fake100" if name == "cifar100" else "fake"
    return name


class TwoPhaseData:
    """Phase-1 / Phase-2 class subsets of one dataset, GPU resident.
    fit:  Phase-1 TRAIN images without augmentation (for PCA / means / probes)
    val:  fixed 10% hold-out of Phase-1 train (never used for gradient steps)"""

    def __init__(self, dataset, task, root, device, smoke=False, val_frac=0.0):
        ds_name = dataset_for(dataset, smoke)
        self.p1_classes, self.p2_classes = make_task(ds_name, task)
        tr = load_dataset(ds_name, root, True, device)
        te = load_dataset(ds_name, root, False, device)
        self.norm = tr.norm
        p1tr, self.p1_val = split_train_val(tr.classes_subset(self.p1_classes), val_frac)
        self.p1_train = p1tr
        self.p2_train = tr.classes_subset(self.p2_classes)
        self.p1_test = te.classes_subset(self.p1_classes)
        self.p2_test = te.classes_subset(self.p2_classes)
        self.n_p1, self.n_p2 = len(self.p1_classes), len(self.p2_classes)

    def shuffle_p1_labels(self, seed):
        """Random-label control: permute Phase-1 TRAINING labels (class balance kept, fixed per seed).
        Test labels are untouched, so test accuracy should fall to chance."""
        g = torch.Generator().manual_seed(4242 + seed)
        perm = torch.randperm(len(self.p1_train), generator=g).to(self.p1_train.y.device)
        self.p1_train = ImageSet(self.p1_train.x, self.p1_train.y[perm], self.p1_train.name, self.p1_train.norm)

    def train_loader(self, which, batch, seed, resize=None):
        ds = self.p1_train if which == 1 else self.p2_train
        return Loader(ds, batch, shuffle=True, augment=True, seed=seed, resize=resize, drop_last=True)

    def eval_loader(self, ds, resize=None, batch=None):
        batch = batch or (128 if resize else 512)  # 224-px ViT inputs need smaller eval batches
        return Loader(ds, batch, shuffle=False, augment=False, resize=resize)
