"""Write the frozen run config from a calibration file.

The calibration directory must not be the experiment directory. This script copies
``configs/default.yaml`` and sets ``diagnostics.residual_cost_ratio`` to the measured
value. That generated file is then the only config used for the pilot and the full run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from diagfid.experiments.config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="configs/default.yaml")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    raw = yaml.safe_load(Path(args.base).read_text()) or {}
    cal = json.loads(Path(args.calibration).read_text())
    ratio = float(cal["residual_cost_ratio"])
    sec = float(cal["seconds_per_cu"])
    raw.setdefault("diagnostics", {})["residual_cost_ratio"] = ratio
    raw["calibration"] = {
        "seconds_per_cu": sec,
        "residual_cost_ratio": ratio,
        "device": cal.get("device"),
        "dtype": cal.get("dtype"),
        "source": str(args.calibration),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
    loaded = load_config(out)
    if abs(loaded["diagnostics"]["residual_cost_ratio"] - ratio) > 1e-12:
        print("generated config did not keep the calibrated ratio", file=sys.stderr)
        return 1
    if abs(loaded["train"]["residual_cost_ratio"] - ratio) > 1e-12:
        print("trainer copy of the ratio diverged", file=sys.stderr)
        return 1
    print(f"wrote {out}")
    print(f"residual_cost_ratio={ratio:.6g} seconds_per_cu={sec:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
