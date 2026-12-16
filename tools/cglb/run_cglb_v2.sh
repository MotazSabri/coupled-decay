#!/usr/bin/env bash
# CGLB rerun of the paper (Table 8): independent seeds, four optimiser settings, head restoration on every task-IL run.
#
# Design:
#   * one CGLB invocation per seed (--seed s --repeats 1), so runs are independent seeds rather than 5 consecutive
#     repeats of one random sequence;
#   * optimiser arms "opt:wd": adam:5e-4 (CGLB default), adam:0 (decay removed), adamw:0.05 (the recommended fix),
#     adam_masked:5e-4 (default decay applied only where the gradient is non-zero), all via cglb_opt_shim.py;
#   * after each task-IL run, decompose_cglb.py restores old output rows from CGLB's own per-task checkpoints and
#     writes the forgetting decomposition; the checkpoints are then deleted (KEEP_MODELS=1 keeps them; CoraFull-CL
#     checkpoints are ~9 MB per task, ~300 MB per run and hyper-parameter setting).
#
# Usage (CGLB_DIR = a clone of https://github.com/QueuQ/CGLB with its requirements installed):
#   CGLB_DIR=~/CGLB GPU=0 bash tools/cglb/run_cglb_v2.sh
#   DATASETS="CoraFull-CL Arxiv-CL" SEEDS="1 2 3" bash tools/cglb/run_cglb_v2.sh     # subsets via env vars
#   python tools/cglb/summarise_cglb_v2.py $OUT > cglb_v2_summary.md
# Layout: $OUT/<backbone>/<opt>_wd<wd>/seed<s>/... (CGLB result_path), logs next to it.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CGLB_DIR="${CGLB_DIR:?set CGLB_DIR to the CGLB clone}"
NCGL="$(cd "$CGLB_DIR/NCGL" && pwd)"
OUT="${OUT:-$PWD/results/cglb_v2}"
GPU="${GPU:-0}"
SEEDS="${SEEDS:-1 2 3 4 5}"        # SEEDS="6 7 8 9 10" later adds five more
DATASETS="${DATASETS:-CoraFull-CL}"
BACKBONES="${BACKBONES:-GCN}"
TASK_METHODS="${TASK_METHODS:-bare lwf}"
CLASS_METHODS="${CLASS_METHODS:-}"                  # e.g. "bare lwf" for a class-IL control (not in the paper)
ARMS="${ARMS:-adam:5e-4 adam:0 adamw:0.05 adam_masked:5e-4}"   # the four settings of the paper
CLASS_ARMS="${CLASS_ARMS:-adam:5e-4 adam:0}"
KEEP_MODELS="${KEEP_MODELS:-0}"
EXTRA="${EXTRA:-}"   # e.g. EXTRA="--ori_data_path /data/graphs"
PY="${PY:-python}"
DECOMP_CPU="${DECOMP_CPU:-0}"   # 1: run the decomposition on CPU (CPU-patched CGLB clone only)

OUT="$(mkdir -p "$OUT" && cd "$OUT" && pwd)"
case "$OUT" in *val*) echo "OUT must not contain 'val' (CGLB renames result files with str.replace('val','te'))"; exit 1;; esac
git -C "$CGLB_DIR" rev-parse HEAD > "$OUT/cglb_commit.txt" 2>/dev/null || true
"$PY" -c "import torch,dgl;print('torch',torch.__version__,'dgl',dgl.__version__,'cuda',torch.version.cuda)" > "$OUT/env.txt" 2>&1 || true

FAILED=()
run_one () {  # backbone dataset mode method arm seed
  local bb=$1 ds=$2 mode=$3 m=$4 arm=$5 s=$6
  local opt=${arm%%:*} wd=${arm#*:}
  local rp="$OUT/$bb/${opt}_wd${wd}/seed$s"
  mkdir -p "$rp"
  local log="$rp/${ds}_${mode}_${m}.log"
  if grep -q "Now in testing" "$log" 2>/dev/null && ! grep -q "Traceback" "$log"; then
    echo "[skip] $bb $ds $mode $m $arm seed $s"
  else
    echo "=== $bb $ds $mode $m $arm seed $s"
    set +e
    CGLB_NCGL="$NCGL" CGLB_OPT="$opt" "$PY" "$HERE/cglb_opt_shim.py" --dataset "$ds" --method "$m" --backbone "$bb" \
      --gpu "$GPU" --ILmode "$mode" --inter-task-edges False --minibatch False --weight-decay "$wd" \
      --seed "$s" --repeats 1 --result_path "$rp" $EXTRA 2>&1 | tee "$log"
    local run_rc=${PIPESTATUS[0]}
    set -e
    if [ "$run_rc" != "0" ] || grep -q "Traceback" "$log"; then
      echo "[FAILED] $bb $ds $mode $m $arm seed $s (exit $run_rc) -> $log"
      FAILED+=("$bb $ds $mode $m $arm seed$s: $log")
      return 0
    fi
  fi
  local rc=0
  if [ "$mode" = "taskIL" ]; then
    # decomposes every task-IL te file in $rp not yet done; checkpoints are deleted only if that succeeded
    set +e
    "$PY" "$HERE/decompose_cglb.py" --result_path "$rp" --ncgl "$NCGL" --gpu "$GPU" \
      $([ "$DECOMP_CPU" = "1" ] && echo --cpu) 2>&1 | tee -a "$rp/decompose.log"
    rc=${PIPESTATUS[0]}
    set -e
    [ "$rc" = "0" ] || { echo "[warn] decomposition failed for $rp (exit $rc); checkpoints kept"; FAILED+=("decompose $rp: $rp/decompose.log"); }
  fi
  if [ "$KEEP_MODELS" != "1" ] && [ "$rc" = "0" ]; then
    local sub=tsk_IL; [ "$mode" = "classIL" ] && sub=cls_IL
    find "$rp" -type d -path "*/$sub/*" -name val_models -prune -exec rm -rf {} +
  fi
}

for bb in $BACKBONES; do
  for ds in $DATASETS; do
    for s in $SEEDS; do
      for m in $TASK_METHODS; do for arm in $ARMS; do run_one "$bb" "$ds" taskIL "$m" "$arm" "$s"; done; done
      for m in $CLASS_METHODS; do for arm in $CLASS_ARMS; do run_one "$bb" "$ds" classIL "$m" "$arm" "$s"; done; done
    done
  done
done
echo "done -> $OUT"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILURES (${#FAILED[@]}):"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
