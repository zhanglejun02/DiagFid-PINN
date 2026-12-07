#!/usr/bin/env bash
# Full hidden-set experiment. Refuses to start unless the pilot gates passed.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python scripts/formal/check_infra.py --require-gpu
if [[ ! -f "$CFG" ]]; then
  echo "缺少 $CFG。先运行 scripts/formal/run_calibrate.sh 和 run_pilot.sh。" >&2
  exit 1
fi
OUT="$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["out_dir"])' "$CFG")"
python scripts/formal/check_pilot.py "$OUT/evaluation/pilot.json"

diagfid plan --config "$CFG"
run_sharded warmup
run_sharded menu
diagfid score --config "$CFG"
run_sharded features

if [[ -n "${DIAGFID_LLM_MODEL:-}" && ( -n "${DIAGFID_LLM_API_KEY:-}" || -n "${OPENAI_API_KEY:-}" ) ]]; then
  diagfid evolve --config "$CFG"
else
  echo "未配置 DIAGFID_LLM_MODEL 和 API key。程序进化只跑数值搜索，主方法将是 evolved_phys_search。"
  diagfid evolve --config "$CFG" --proposers mutation
fi
diagfid evaluate --config "$CFG"
diagfid report --config "$CFG"
python scripts/formal/check_result.py "$OUT/evaluation/summary.json"
echo "完整实验结束。报告在 $OUT/report/report.md。"
