#!/usr/bin/env bash
# Development-set pilot only. Does not evolve programs or score hidden cases.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python scripts/formal/check_infra.py --require-gpu
if [[ ! -f "$CFG" ]]; then
  echo "缺少 $CFG。先运行 scripts/formal/run_calibrate.sh。" >&2
  exit 1
fi
diagfid plan --config "$CFG"
run_sharded warmup --splits dev
run_sharded menu --splits dev
diagfid score --config "$CFG" --splits dev
run_sharded features --splits dev
diagfid pilot --config "$CFG"
PILOT_JSON="$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["out_dir"])' "$CFG")/evaluation/pilot.json"
set +e
python scripts/formal/check_pilot.py "$PILOT_JSON"
status=$?
set -e
if [[ "$status" -ne 0 ]]; then
  echo "先导未通过（退出码 ${status}）。不要运行 scripts/formal/run_full.sh。" >&2
  exit "$status"
fi
echo "先导通过。检查 report/pilot.md 中的特征×预测头表并确认预测头后，运行 scripts/formal/run_evolve_pilot.sh。"
