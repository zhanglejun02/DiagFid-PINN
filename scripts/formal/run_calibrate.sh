#!/usr/bin/env bash
# Measure seconds per CU on this GPU and write the frozen experiment config.
set -euo pipefail
source "$(dirname "$0")/common.sh"
python scripts/formal/check_infra.py --require-gpu
mkdir -p "$CALIBRATE_DIR"
diagfid calibrate --config configs/default.yaml --out "$CALIBRATE_DIR"
python scripts/formal/prepare_config.py \
  --base configs/default.yaml \
  --calibration "$CALIBRATE_DIR/calibration.json" \
  --out "$CFG"
python scripts/formal/verify_gpu_pipeline.py \
  --config "$CFG" \
  --require-gpu \
  --out "$CALIBRATE_DIR/pipeline_verification.json"
python scripts/compute_budget.py "$CFG" \
  --sec-per-cu "$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["seconds_per_cu"])' "$CALIBRATE_DIR/calibration.json")"
echo "标定与 GPU 训练管线验收完成。接下来运行 scripts/formal/run_pilot.sh。不要把标定目录当成实验目录。"
