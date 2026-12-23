"""Best-checkpoint recovery on the 15 stored trajectories (CPU-only)."""
from __future__ import annotations
import argparse, glob, json, math, os, statistics as st
import numpy as np

def tikh(G, d, lam=1e-8):
    vals, vecs = np.linalg.eigh(0.5 * (G + G.T)); vals = np.maximum(vals, 0.0)
    c = vecs.T @ d
    return math.sqrt(float(np.sum(c * c / (vals + lam))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="/data/zhanglejun/traj_pilot/trajectories")
    ap.add_argument("--snapshots", default="/data/zhanglejun/traj_pilot/snapshots")
    ap.add_argument("--results2d", default="/data/zhanglejun/complete_basis_traj/results")
    ap.add_argument("--resultsheat", default="/data/zhanglejun/complete_basis_traj_heat/results")
    ap.add_argument("--out", default="/data/zhanglejun/traj_bestckpt.json")
    args = ap.parse_args()
    rows = []
    for p in sorted(glob.glob(os.path.join(args.traj, "*.json"))):
        rec = json.load(open(p)); cid = rec["config_id"]
        for r in rec["records"]:
            cu = int(round(r["cu"]))
            name = f"{cid}__cu{cu:05d}"
            npz = None
            for d in (args.results2d, args.resultsheat):
                q = os.path.join(d, name + ".npz")
                if os.path.exists(q): npz = q; break
            if npz is None: continue
            z = np.load(npz)
            E = tikh(z["G"], z["d_top"]) * abs(float(z["v_norm"]))
            snap = torch_load(os.path.join(args.snapshots, name + ".pt"))
            w = snap.get("weighting_state", {}).get("weights", {})
            terms = r["terms"]
            total = sum(float(w.get(k, 0.0)) * float(v) for k, v in terms.items() if k in w)
            rows.append({"config_id": cid, "family": rec["family"], "cu": cu,
                         "err": float(z["err_l2"]), "ref": float(z["ref_l2"]),
                         "E": E, "res": float(terms.get("res", 0.0)),
                         "total_loss": total, "weights": w, "name": name})
    # choose checkpoints per trajectory
    methods = {"last": lambda r: max(r, key=lambda x: x["cu"]),
               "min_res": lambda r: min(r, key=lambda x: x["res"]),
               "min_loss": lambda r: min(r, key=lambda x: x["total_loss"]),
               "min_E": lambda r: min(r, key=lambda x: x["E"])}
    by = {}
    for row in rows: by.setdefault(row["config_id"], []).append(row)
    report = []
    for cid, rr in sorted(by.items()):
        last = methods["last"](rr); oracle = min(rr, key=lambda x: x["err"])
        out = {"config_id": cid, "family": rr[0]["family"], "n": len(rr),
               "oracle_cu": oracle["cu"], "oracle_rel": oracle["err"] / oracle["ref"]}
        for key, fn in methods.items():
            x = fn(rr)
            out[key] = {"cu": x["cu"], "rel": x["err"] / x["ref"],
                        "ratio_to_last": (x["err"] / x["ref"]) / (last["err"] / last["ref"])}
        out["last_rel"] = last["err"] / last["ref"]
        report.append(out)
    # aggregate
    agg = {}
    for key in methods:
        rels = [r[key]["rel"] for r in report]
        agg[key] = {"median_rel": st.median(rels),
                    "geomean_ratio_to_last": math.exp(st.mean([math.log(r[key]["rel"] / r["last_rel"]) for r in report]))}
    agg["oracle"] = {"median_rel": st.median([r["oracle_rel"] for r in report])}
    json.dump({"aggregate": agg, "trajectories": report}, open(args.out, "w"), indent=1)
    print("aggregate", json.dumps(agg, indent=1), flush=True)
    for fam in sorted({r["family"] for r in report}):
        rr = [r for r in report if r["family"] == fam]
        print(fam, {k: round(st.median([x[k]["rel"] for x in rr]), 8) for k in methods},
              "oracle", round(st.median([x["oracle_rel"] for x in rr]), 8))

def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)

if __name__ == "__main__":
    main()
