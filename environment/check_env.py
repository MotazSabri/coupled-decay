"""Check that the active environment matches the paper's and record its fingerprint.

  conda activate cl-decay && python environment/check_env.py
Writes environment/fingerprint_<torch version>.json. Exit 1 on a mismatch.
"""
import argparse
import json
import os
import platform
import subprocess
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", default="2.8.0")
    args = ap.parse_args()
    problems = []
    fp = {"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
          "cudnn": torch.backends.cudnn.version(), "platform": platform.platform()}
    for mod in ("torchvision", "numpy", "scipy", "sklearn", "timm"):
        try:
            fp[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            fp[mod] = f"missing ({type(e).__name__})"
    if not torch.__version__.startswith(args.expect):
        problems.append(f"torch {torch.__version__}, expected {args.expect}")
    if torch.version.cuda != "12.8":
        problems.append(f"torch CUDA build {torch.version.cuda}, expected 12.8")
    if not torch.cuda.is_available():
        problems.append("CUDA not available")
    else:
        fp["gpu"] = torch.cuda.get_device_name(0)
        fp["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        fp["arch_list"] = torch.cuda.get_arch_list()
        if "RTX PRO 4500" not in fp["gpu"]:
            problems.append(f"GPU is {fp['gpu']}, the paper used an NVIDIA RTX PRO 4500 Blackwell")
        if "sm_120" not in fp["arch_list"]:
            problems.append("this torch build has no sm_120 (Blackwell) kernels")
        try:
            fp["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                          capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            fp["driver"] = "unknown"
        # deterministic kernels available and repeatable within the session
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        outs = []
        for _ in range(2):
            torch.manual_seed(0)
            conv = torch.nn.Conv2d(3, 16, 3).cuda()
            x = torch.randn(64, 3, 32, 32, device="cuda", requires_grad=True)
            conv(x).square().sum().backward()
            outs.append((conv.weight.grad.clone(), x.grad.clone()))
        if not all(torch.equal(a, b) for a, b in zip(*outs)):
            problems.append("two identical deterministic conv backward passes differ")
    print(json.dumps(fp, indent=1))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"fingerprint_{torch.__version__.split('+')[0]}.json")
    with open(out, "w") as f:
        json.dump({**fp, "problems": problems}, f, indent=1)
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"\nOK: matches the paper's PyTorch {args.expect} environment (fingerprint in {out})")
    print("Note: the driver version was not recorded for the original runs; record yours (above) for the paper.")


if __name__ == "__main__":
    main()
