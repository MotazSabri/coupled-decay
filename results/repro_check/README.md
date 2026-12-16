# Reproducibility checks

- `rerun_comparison.csv`: before the final run that produced `results/`, 630 runs (605 E13 cells, all 15 E10 and
  all 10 E16 runs) had already been computed with the same code and environment. The final run reproduced every
  one of them bit-for-bit: every measured field (accuracy matrices, probe accuracies, head norms, per-element
  traces) is identical. The CSV lists each file.
- `repro_diag.txt` and `gate_log.txt`: the PyTorch version alone changes results. The same code and seed
  (20-task ER, Adam + L2 1e-4, seed 3) gives identical results under PyTorch 2.8.0 + CUDA 12.8 (cuDNN 9.10). These logs predate the release layout, so their commands use the
  earlier names `results_tmlr/` and `run_all.py`.

`python tools/repro_gate.py --gpu 0` repeats the check on your machine (about 3 minutes).
