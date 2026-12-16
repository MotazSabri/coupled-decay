# Coupled Weight Decay Inflates Forgetting in Continual Learning

Code, result files and paper source for the article of the same name (submitted to *Neurocomputing*).

In PyTorch, `torch.optim.Adam(weight_decay=λ)` adds `λw` to the gradient *before* Adam's per-parameter
normalisation (coupled decay); `torch.optim.AdamW` applies the decay after it. In continual learning, parameters that
the current task does not use (the output rows of past and future tasks, gradient-silent backbone weights) are then
pushed toward zero at a rate set by the learning rate rather than by `λ`. The paper measures what this costs on
standard benchmarks, a pretrained ViT and the CGLB graph benchmark, and identifies the mechanisms with interventions.

**Every number, table and figure in the paper and its supplement is generated from the result files in `results/`**
by one script, with no GPU. Start there if you want to check a claim.

---

## 1. Check the paper's numbers (no GPU, about a minute)

```bash
conda env create -f environment/environment.yml      # or: pip install -r requirements.txt
conda activate cl-decay
python -m analysis.make_paper_nc                     # reads results/, writes paper/generated/
git diff --stat paper/generated                      # empty: the stored numbers are reproduced exactly
```

## 2. Where each result comes from

`python reproduce.py --list` prints every job with its full command. Groups follow the paper:

| Paper | What | `reproduce.py --only …` | Result folder |
|---|---|---|---|
| Table 1, Fig. 1 | 20-task Split CIFAR-100, ResNet-18: methods × optimisers, decay sweep | `benchmark` | `results/e13_benchmark_optim` |
| Sec. 4.2, Table S4 | Learning rate tuned per optimiser | `learning_rate` | same |
| Sec. 4.3, Table S2, Sec. S10 | Sequence length; Split CIFAR-10 | `length` | same |
| Table 2, Table S5 | Class-incremental ER, recency bias, future-row re-initialisation | `class_incremental` | same |
| Sec. 4.5, Table S3 | EWC strength re-tuned per optimiser | `ewc_strength` | same |
| Table 3, Table S10 | Pretrained ViT-S/16: fine-tuned and frozen backbone | `vit` | `results/e14_vit_cl` |
| Table 4, Table S7 | Two-phase head erasure (E10) | `head_erasure` | `results/e10_head_erasure` |
| Table 5 | Future-head pre-erasure control | `head_erasure` | `results/e13_benchmark_optim` |
| Table 6 | Optimiser state kept across tasks | `optimiser_state` | `results/e13_benchmark_optim` |
| Table 7 | Kept-state onset: measured vs predicted half-life (E16) | `optimiser_state` | `results/e16_kept_state_onset` |
| Sec. 7, Table S9 | Masking decay on gradient-silent backbone weights (E12) | `backbone` | `results/e12_silent_erasure` |
| Table 8, Sec. S12 | CGLB rerun with its own code | see §4 below | `results/cglb_v2` |
| Sec. 8, Sec. S14 | Scan of public continual-learning code | see §5 below | `tools/audit` |
| Table S6 | Per-seed results | (from the above) | |

A result file is named `<benchmark>__<method>__<optimiser>__<head>__s<seed>.json` and holds the full accuracy
matrix, probe accuracies, head norms and the run's arguments.

## 3. Rerun the experiments (GPU)

```bash
python reproduce.py --smoke                           # a few minutes on CPU, synthetic data: every job runs end to end
python reproduce.py --only benchmark --gpu 0          # one group
python reproduce.py --all --gpu 0                     # everything except CGLB: several GPU-days on one GPU
python -m pytest -q tests                             # unit tests (CPU, ~1 min)
```

Runs are resumable (an existing result file is skipped) and write to `results/` unless you pass `--out`. CIFAR-10/100
download automatically into `data/`; the ViT weights (`vit_small_patch16_224`, augreg in21k→in1k) download through
`timm` on first use.

**Determinism and versions.** All runs use deterministic kernels. Bit-for-bit reproduction needs the same PyTorch
build; the final code was run with PyTorch 2.8.0 + CUDA 12.8 on an NVIDIA RTX PRO 4500 Blackwell
(`environment/environment.yml`). To check your setup against a stored run:

```bash
python environment/check_env.py          # records your software fingerprint
python tools/repro_gate.py --gpu 0       # reruns one stored cell (~3 min) and compares it bit-for-bit
```

Every result file records the environment it was produced in under the key `env` (code version, PyTorch, CUDA,
cuDNN, determinism settings, GPU). `results/MANIFEST.csv` lists every result file with its seed, environment and
SHA-256 checksum (`python tools/make_manifest.py` rebuilds it).

## 4. CGLB rerun

CGLB's code is used as released except for two API updates DGL 2 requires, both in `tools/cglb/dgl2.patch`: the
message function `copy_src` renamed `copy_u` (`NCGL/Backbones/gnnconv.py`), and an alias for the renamed
`NodeDataLoader` (`NCGL/Backbones/utils.py`; the full-graph setting we run does not use it).
`tools/cglb/cglb_opt_shim.py` swaps only the optimiser constructor, so no CGLB file changes between the optimiser
settings.

```bash
cd ~/CGLB && git apply /path/to/this/repo/tools/cglb/dgl2.patch && cd -
CGLB_DIR=~/CGLB GPU=0 bash tools/cglb/run_cglb_v2.sh   # 5 seeds x 4 optimiser settings, CoraFull-CL, GCN
python tools/cglb/summarise_cglb_v2.py results/cglb_v2
python tools/cglb/compare_task_graphs.py <old task-graph dir> <new task-graph dir>   # CGLB's 35 task graphs, old vs new DGL
```

After each run, `decompose_cglb.py` restores every old task's output rows from CGLB's own per-task checkpoints and
writes the forgetting decomposition next to CGLB's result files; checkpoints are deleted afterwards (`KEEP_MODELS=1`
keeps them, about 300 MB per run).

## 5. Scan of public code

`tools/audit/` holds the sample (`sample.csv`, fixed before any repository was inspected; rules in
`SAMPLE_RULES.md`), the static scan (`extract.py`, `classify.py`, `run_audit.sh`), and the manual verification of
every flagged repository (`audit_verified.csv`, `audit_levels.csv`, `audit_evidence.md`). The verdicts describe the
code each repository ships, not the runs behind its paper.

## Repository layout

```
reproduce.py          every experiment of the paper, grouped by section
experiments/          e10 (head erasure), e12 (silent backbone weights), e13 (benchmark; uses e7_split_cifar100),
                      e14 (pretrained ViT), e16 (kept-state onset)
common/               data, models, training loop, optimisers (incl. masked decay), probes, statistics
analysis/             make_paper.py + make_paper_nc.py: result files -> paper/generated/
tools/                cglb/ (CGLB rerun), audit/ (code scan), repro_gate.py, make_manifest.py
tests/                unit tests of the mechanism, the half-life formula and the CGLB tools
results/              every result file the paper uses (~25 MB) and MANIFEST.csv
paper/                LaTeX source of the article and its supplement
environment/          conda environment and fingerprint check
```

The code base grew over several rounds of experiments; some modules in `common/` (for example `gdc.py`, `scores.py`)
also serve measurements that this paper does not report.

## Citation and licence

See `CITATION.cff`. Code is released under the MIT licence (`LICENSE`); result files and the code scan under
CC BY 4.0.
