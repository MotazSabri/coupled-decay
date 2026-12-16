#!/bin/bash
# Codebase audit: how often continual-learning code uses torch Adam with coupled weight decay.
# Clones each repo in sample.csv (code and config files only), extracts optimizer settings, deletes the clone.
# Disk use stays at roughly (parallel jobs x largest repo). Resumable: repos with a JSON in out/ are skipped.
# Usage: bash tools/audit/run_audit.sh [parallel_jobs=8] [work_dir=/tmp/cl_audit]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
P="${1:-8}"; WORK="${2:-/tmp/cl_audit}"
OUT="$HERE/out"; mkdir -p "$OUT" "$WORK"
export HERE WORK OUT
one() {
  repo="$1"; name="$(echo "$repo" | tr '/' '_')"; dest="$WORK/$name"
  [ -s "$OUT/$name.json" ] && return 0
  rm -rf "$dest"
  if timeout 300 git clone -q --depth 1 --filter=blob:limit=2m --no-checkout "https://github.com/$repo.git" "$dest" 2>/dev/null; then
    ( cd "$dest" && git sparse-checkout set --no-cone '*.py' '*.yaml' '*.yml' '*.json' '*.sh' '*.cfg' '*.ini' '*.toml' '*.ipynb' >/dev/null 2>&1 \
      && timeout 300 git checkout -q 2>/dev/null ) || echo "partial checkout: $repo"
  else
    echo "clone failed: $repo"
  fi
  python3 -I "$HERE/extract.py" one "$repo" "$dest" "$OUT/$name.json"
  rm -rf "$dest"
}
export -f one
tail -n +2 "$HERE/sample.csv" | cut -d, -f2 | xargs -P "$P" -I{} bash -c 'one "$@"' _ {} 2>&1 | tee "$HERE/audit.log"
python3 -I "$HERE/classify.py" "$OUT" "$HERE/sample.csv" "$HERE/audit_labels.csv" "$HERE/audit_evidence.md"
echo "Done. Send tools/audit/audit_labels.csv, tools/audit/audit_evidence.md and tools/audit/audit.log"
