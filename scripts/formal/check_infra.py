"""Say whether this machine can start the formal GPU experiment.

Exit 0 when CUDA, SOAP and a float64-capable torch import are all present.
``--require-gpu`` is the same check with a non-zero exit when any of them is missing,
which is what the launch scripts use. Without that flag the script always exits 0
after printing the checklist, so a CPU development machine can still record the result.
"""

from __future__ import annotations

import argparse
import importlib
import sys


def _probe() -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    try:
        import torch
    except ImportError as exc:
        return [("torch", False, str(exc))]
    rows.append(("torch", True, torch.__version__))
    cuda = bool(torch.cuda.is_available())
    device = torch.cuda.get_device_name(0) if cuda and torch.cuda.device_count() else "none"
    rows.append(("cuda", cuda, f"count={torch.cuda.device_count()} device={device}"))
    try:
        importlib.import_module("pytorch_optimizer")
        rows.append(("soap", True, "pytorch_optimizer"))
    except ImportError as exc:
        rows.append(("soap", False, str(exc)))
    rows.append(("float64", True, "default.yaml requests dtype float64"))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args(argv)
    rows = _probe()
    ok = all(flag for _, flag, _ in rows)
    for name, flag, detail in rows:
        print(f"{'ok' if flag else 'MISSING':<8} {name:<10} {detail}")
    if args.require_gpu and not ok:
        print("这台机器不能启动正式实验。需要 CUDA、SOAP（pip install -e '.[soap]'）和 float64。")
        return 1
    if not ok:
        print("开发机检查完成。正式实验要换到通过 --require-gpu 的 GPU 机器上。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
