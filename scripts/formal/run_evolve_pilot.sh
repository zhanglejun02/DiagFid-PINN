#!/usr/bin/env bash
# Public-data LLM preflight and short evolution pilot (dev + promotion only; never touches hidden).
set -euo pipefail
source "$(dirname "$0")/common.sh"
python scripts/formal/check_infra.py --require-gpu
if [[ ! -f "$CFG" ]]; then
  echo "缺少 $CFG。先运行 scripts/formal/run_calibrate.sh 和 run_pilot.sh。" >&2
  exit 1
fi
OUT="$(python -c 'import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))["out_dir"])' "$CFG")"
python scripts/formal/check_pilot.py "$OUT/evaluation/pilot.json"

LLM_FLAGS=(--require-llm)
if [[ "${DIAGFID_ALLOW_NO_LLM:-0}" == "1" ]]; then
  echo "DIAGFID_ALLOW_NO_LLM=1：允许仅运行数值搜索预检（不含 diagfid 主臂）。"
  LLM_FLAGS=()
elif [[ -z "${DIAGFID_LLM_MODEL:-}" || ( -z "${DIAGFID_LLM_API_KEY:-}" && -z "${OPENAI_API_KEY:-}" ) ]]; then
  echo "缺少 DIAGFID_LLM_MODEL 或 API key（DIAGFID_LLM_API_KEY / OPENAI_API_KEY）。" >&2
  echo "正式实验必须先在公开集上通过真实 LLM 预检；若确需仅跑数值搜索对照，请显式设 DIAGFID_ALLOW_NO_LLM=1。" >&2
  exit 1
fi

diagfid plan --config "$CFG"
run_sharded warmup --splits dev promotion
run_sharded menu --splits dev promotion
diagfid score --config "$CFG" --splits dev promotion
run_sharded features --splits dev promotion

if [[ "${#LLM_FLAGS[@]}" -gt 0 ]]; then
  diagfid evolve-pilot --config "$CFG" "${LLM_FLAGS[@]}"
  python scripts/formal/check_preflight.py "$OUT/evaluation/evolve_pilot.json" --require-llm
else
  diagfid evolve-pilot --config "$CFG"
  python scripts/formal/check_preflight.py "$OUT/evaluation/evolve_pilot.json"
fi
echo "公开集进化预检完成。报告在 $OUT/report/evolve_pilot.md。确认预测头与配置冻结后再运行 scripts/formal/run_full.sh。"
