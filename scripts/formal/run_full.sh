#!/usr/bin/env bash
# Full experiment: freezes evolved programs on public data BEFORE touching any hidden cases.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python scripts/formal/check_infra.py --require-gpu
if [[ ! -f "$CFG" ]]; then
  echo "缺少 $CFG。先运行 scripts/formal/run_calibrate.sh、run_pilot.sh 和 run_evolve_pilot.sh。" >&2
  exit 1
fi
OUT="$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["out_dir"])' "$CFG")"
python scripts/formal/check_pilot.py "$OUT/evaluation/pilot.json"

ALLOW_NO_LLM="${DIAGFID_ALLOW_NO_LLM:-0}"
if [[ "$ALLOW_NO_LLM" != "1" ]]; then
  if [[ -z "${DIAGFID_LLM_MODEL:-}" || ( -z "${DIAGFID_LLM_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ) ]]; then
    echo "缺少 DIAGFID_LLM_MODEL 或 API key。正式实验默认禁止静默降级为纯数值搜索。" >&2
    echo "请先配置语言模型并运行 scripts/formal/run_evolve_pilot.sh；若确需仅跑数值搜索，请显式设 DIAGFID_ALLOW_NO_LLM=1。" >&2
    exit 1
  fi
  python scripts/formal/check_preflight.py "$OUT/evaluation/evolve_pilot.json" --require-llm
fi

# Phase 1: complete public splits and freeze all evolved programs before running hidden cases.
diagfid plan --config "$CFG"
run_sharded warmup --splits dev promotion
run_sharded menu --splits dev promotion
diagfid score --config "$CFG" --splits dev promotion
run_sharded features --splits dev promotion

if [[ "$ALLOW_NO_LLM" == "1" ]]; then
  echo "DIAGFID_ALLOW_NO_LLM=1：仅运行数值搜索进化（主方法将是 evolved_phys_search）。"
  diagfid evolve --config "$CFG" --proposers mutation
else
  diagfid evolve --config "$CFG" --require-llm
fi

# Phase 2: run and score the hidden split only after every evolved program is frozen.
run_sharded warmup --splits hidden
run_sharded menu --splits hidden
diagfid score --config "$CFG" --splits hidden
run_sharded features --splits hidden

diagfid evaluate --config "$CFG"
diagfid report --config "$CFG"
if [[ "$ALLOW_NO_LLM" == "1" ]]; then
  python scripts/formal/check_result.py "$OUT/evaluation/summary.json"
else
  python scripts/formal/check_result.py "$OUT/evaluation/summary.json" --require-diagfid
fi
echo "完整实验结束。报告在 $OUT/report/report.md。"
