# Shared paths for the formal GPU run. Source this file; do not execute it.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
CFG="${DIAGFID_CONFIG:-$ROOT/configs/generated/diagfid_v21.yaml}"
CALIBRATE_DIR="${DIAGFID_CALIBRATE_DIR:-$ROOT/runs/calibrate}"

run_sharded() {
  local stage="$1"
  local ids=()
  if [[ -n "${GPU_IDS:-}" ]]; then
    IFS=',' read -r -a ids <<< "$GPU_IDS"
  else
    local n="${NGPU:-4}"
    local i
    for ((i = 0; i < n; i++)); do
      ids+=("$i")
    done
  fi
  local pids=()
  local i
  for i in "${!ids[@]}"; do
    echo "shard $i/${#ids[@]} on GPU ${ids[$i]}: diagfid $stage"
    CUDA_VISIBLE_DEVICES="${ids[$i]}" diagfid "$stage" --config "$CFG" --shard "$i/${#ids[@]}" &
    pids+=("$!")
  done
  local fail=0 pid
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  return "$fail"
}
