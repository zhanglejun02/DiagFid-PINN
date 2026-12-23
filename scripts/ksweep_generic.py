"""Generic K-sweep at a chosen quadrature level (used for the level-4 follow-up)."""
from __future__ import annotations
import argparse, glob, json, os
from pathlib import Path
import numpy as np, torch
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.interpreter import Interpreter
from diagfid.experiments.config import load_config
from diagfid.experiments.pipeline import cell_grid, cost_model, predict
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.reference.references import load_or_build
from complete_basis_pilot import basis_program, trapezoid_weights  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='/data/zhanglejun/pilot_data/config_lvl4.json')
    ap.add_argument('--plan', default='/data/zhanglejun/pilot_data/plan.json')
    ap.add_argument('--refs', default='/data/zhanglejun/pilot_data/refs_all')
    ap.add_argument('--snapshots', default='/data/zhanglejun/dim2_snaps')
    ap.add_argument('--out', default='/data/zhanglejun/ksweep_lvl4')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--level', type=int, default=4)
    ap.add_argument('--ks', default='1,2,3,4')
    ap.add_argument('--families', default='')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    cfg = load_config(args.config); cfg['train']['device'] = args.device
    plan = json.load(open(args.plan)); by = {c['config_id']: c for c in plan['configs']}
    fams = {f for f in args.families.split(',') if f}
    ks = [int(k) for k in args.ks.split(',')]
    files = sorted(glob.glob(f'{args.snapshots}/*.pt'))
    if fams:
        files = [f for f in files if os.path.basename(f).split('-')[0] in fams]
    i, n = (int(x) for x in args.shard.split('/')); files = files[i::n]
    out = Path(args.out) / 'results'; out.mkdir(parents=True, exist_ok=True)
    print(f'shard {i}/{n}: {len(files)} files, ks={ks}, level={args.level}', flush=True)
    for path in files:
        name = os.path.basename(path)[:-3]
        marker = out / f'{name}.npz'
        if marker.exists(): continue
        cid = name.split('__')[0]; c = by[cid]
        pb = make_problem(c['family'], c['params'])
        snap = torch.load(path, map_location='cpu', weights_only=False)
        tr = Trainer.from_snapshot(pb, snap, args.device)
        ref = load_or_build(c['family'], c['params'], f'{args.refs}/{cid}.npz',
                            cfg['reference']['grids'].get(c['family']))
        u = ref.values.reshape(-1)
        P = torch.tensor(ref.points(), dtype=tr.dtype, device=tr.device)
        pred = predict(tr.model, P).astype(np.float64)
        w = trapezoid_weights(ref.axes).reshape(-1)
        err = float(np.sqrt(np.sum(w * (pred - u) ** 2))); ref_l2 = float(np.sqrt(np.sum(w * u ** 2)))
        cache = FieldCache(pb, tr.model, cell_grid(cfg, pb.domain), tr.dtype, tr.device)
        data = {'err_l2': err, 'ref_l2': ref_l2, 'level': np.asarray(args.level)}
        for k in ks:
            prog = basis_program(pb, k)
            interp = Interpreter(cache, cost_model(cfg), cfg['diagnostics']['scan_level'],
                                 certified=True, level_floor=args.level)
            res = interp.run(prog)
            b = interp.certified_bound(prog, level=args.level, res=res)
            data[f'G{k}'] = np.asarray(b['G'], dtype=float)
            data[f'd{k}'] = np.asarray(b['d'], dtype=float)
            data[f'ids{k}'] = np.asarray(b['ids'])
            data[f'vnorm{k}'] = np.asarray(b['v_norm'])
        np.savez_compressed(marker, **data)
        print(name, flush=True)


if __name__ == '__main__':
    main()
