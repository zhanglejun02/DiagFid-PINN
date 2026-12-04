"""Configuration plan: splits, training seeds, development orders and leakage checks."""

from __future__ import annotations

import numpy as np

from diagfid.experiments.tasks import sample_params
from diagfid.utils.io import stable_hash
from diagfid.utils.seeding import derive_seed

SPLITS = ("dev", "promotion", "hidden")


def make_plan(cfg: dict) -> dict:
    master = cfg["seed"]
    configs = []
    for fam, counts in cfg["tasks"].items():
        rng = np.random.default_rng(derive_seed(master, "params", fam))
        for split in SPLITS:
            for i in range(counts.get(split, 0)):
                params = sample_params(fam, rng, cfg["param_space"].get(fam))
                cid = f"{fam}-{split[:3]}-{i:02d}"
                seeds = [derive_seed(master, cid, "train", k) for k in range(cfg["seeds"][split])]
                configs.append({"config_id": cid, "family": fam, "split": split,
                                "params": params, "seeds": seeds})
    dev = [c for c in configs if c["split"] == "dev"]
    orders = {name: dev_order(name, dev, cfg) for name in cfg["dev_orders"]}
    rep_cfg = cfg["budget"]["replicates"]
    replicated = []
    for fam in cfg["tasks"]:
        fam_dev = [c["config_id"] for c in dev if c["family"] == fam]
        replicated += fam_dev[: rep_cfg["configs_per_family"]]
    fp_n = cfg["diagnostics"]["fingerprint_configs"]
    rng = np.random.default_rng(derive_seed(master, "fingerprint"))
    hidden = [c["config_id"] for c in configs if c["split"] == "hidden"]
    fingerprint = sorted(rng.choice(hidden, min(fp_n, len(hidden)), replace=False).tolist())
    plan = {"configs": configs, "dev_orders": orders, "replicated": replicated,
            "fingerprint_configs": fingerprint, "held_out_families": cfg["held_out_families"]}
    check_plan(plan)
    return plan


def dev_order(name: str, dev: list[dict], cfg: dict) -> list[str]:
    fams = [f for f in cfg["family_order"] if any(c["family"] == f for c in dev)]
    by_fam = {f: [c["config_id"] for c in dev if c["family"] == f] for f in fams}
    if name == "blocked":
        return [cid for f in fams for cid in by_fam[f]]
    if name == "blocked_reverse":
        return [cid for f in reversed(fams) for cid in by_fam[f]]
    if name == "stratified":
        rng = np.random.default_rng(derive_seed(cfg["seed"], "order", name))
        pools = {f: list(rng.permutation(by_fam[f])) for f in fams}
        out = []
        while any(pools.values()):
            for f in rng.permutation(fams):
                if pools[f]:
                    out.append(str(pools[f].pop()))
        return out
    raise ValueError(f"unknown development order {name!r}")


def check_plan(plan: dict) -> None:
    configs = plan["configs"]
    ids = [c["config_id"] for c in configs]
    assert len(set(ids)) == len(ids), "duplicate configuration ids"
    seen: dict[str, str] = {}
    for c in configs:
        h = stable_hash({"family": c["family"], "params": c["params"]})
        if h in seen and seen[h] != c["split"]:
            raise AssertionError(f"parameter instance shared across splits: {c['config_id']}")
        seen[h] = c["split"]
    seeds = [s for c in configs for s in c["seeds"]]
    assert len(set(seeds)) == len(seeds), "training seeds must not repeat across configurations"
    for fam in plan["held_out_families"]:
        bad = [c["config_id"] for c in configs if c["family"] == fam and c["split"] != "hidden"]
        assert not bad, f"held-out family {fam} leaks into {bad}"
    dev_ids = {c["config_id"] for c in configs if c["split"] == "dev"}
    for name, order in plan["dev_orders"].items():
        assert set(order) == dev_ids and len(order) == len(dev_ids), f"bad order {name}"


def cases(plan: dict, splits=SPLITS) -> list[dict]:
    out = []
    for c in plan["configs"]:
        if c["split"] not in splits:
            continue
        for k, seed in enumerate(c["seeds"]):
            out.append({"case_id": f"{c['config_id']}_s{k}", "config_id": c["config_id"],
                        "family": c["family"], "split": c["split"], "params": c["params"],
                        "seed": seed, "seed_index": k})
    return out


def shard(items: list, spec: str | None) -> list:
    if not spec:
        return items
    i, n = (int(v) for v in spec.split("/"))
    return [x for j, x in enumerate(items) if j % n == i]
