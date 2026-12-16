"""List every stored result file with its experiment, seed, recorded environment and checksum.

  python tools/make_manifest.py            # writes results/MANIFEST.csv

The environment comes from the "env" stamp that common.utils.save_json adds to every result file.
"""
import csv
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results")


def main():
    rows = []
    for root, _, files in os.walk(RESULTS):
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, RESULTS)
            if rel == "MANIFEST.csv":
                continue
            with open(p, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            row = {"file": rel, "experiment": rel.split(os.sep)[0], "seed": "", "code_version": "", "torch": "",
                   "cudnn": "", "deterministic": "", "gpu": "", "sha256": digest}
            if f.endswith(".json"):
                try:
                    with open(p) as fh:
                        d = json.load(fh)
                except ValueError:
                    d = {}
                if isinstance(d, dict):
                    row["seed"] = d.get("seed", "")
                    env = d.get("env") or {}
                    row["code_version"] = env.get("code_version", "")
                    row["torch"] = env.get("torch") or d.get("torch_version", "") or ""
                    row["cudnn"] = env.get("cudnn") or d.get("cudnn_version", "") or ""
                    row["deterministic"] = env.get("deterministic_algorithms", d.get("deterministic", ""))
                    row["gpu"] = env.get("gpu", "")
            if not row["seed"]:
                m = re.search(r"(?:__s|seed)(\d+)", rel)
                row["seed"] = m.group(1) if m else ""
            rows.append(row)
    rows.sort(key=lambda r: r["file"])
    out = os.path.join(RESULTS, "MANIFEST.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> {out}")


if __name__ == "__main__":
    main()
