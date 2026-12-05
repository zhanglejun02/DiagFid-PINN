"""Hidden-set evaluation: mechanism regret at the fixed continuation budget, and deployment
results at equal total budget obtained by truncating the full-menu trajectories.

Truncation uses the last saved state whose actual consumed CU is within the remaining budget.
Nominal checkpoint fractions are not a budget. A fresh run given budget B never keeps a step
that would finish above B, and its parameters match the prefix of a longer run at the same
consumed CU (tests/test_trainer_actions.py).
"""

from __future__ import annotations

import logging

import numpy as np

from diagfid import ACTIONS
from diagfid.analysis import stats
from diagfid.diagnostics.dsl import Program
from diagfid.evolution.evaluator import Case, ProgramEvaluator, base_matrix, loss_matrix
from diagfid.evolution.policy import DecisionListLearner
from diagfid.experiments.gates import effect_target, feature_gain, node1_gate, node2_gate
from diagfid.experiments.methods import Method, method_registry
from diagfid.experiments.pipeline import (
    STATIC_PROGRAMS,
    build_cases,
    clean_err,
    cost_model,
    index_within_budget,
    model_loader,
)
from diagfid.experiments.store import Store
from diagfid.heads.evaluation import grouped_cv, regrets
from diagfid.heads.models import BestFixed, KNNHead, PerFamilyBestFixed, RidgeHead, TreeHead

log = logging.getLogger("diagfid")

HEADS = {"ridge": RidgeHead, "trees": TreeHead, "knn": KNNHead, "best_fixed": BestFixed,
         "family_best_fixed": PerFamilyBestFixed, "policy": DecisionListLearner}


class FeatureBank:
    def __init__(self, cfg, store: Store, cases: list[Case], evolved: dict[str, Program],
                 evaluator: ProgramEvaluator):
        self.cfg, self.store, self.evolved, self.ev = cfg, store, evolved, evaluator
        self.static = {c.case_id: store.load(f"features/{c.case_id}.json") for c in cases
                       if store.exists(f"features/{c.case_id}.json")}
        self.oracle = store.load("features/oracle.json") if store.exists(
            "features/oracle.json") else {}
        self.base_keys = sorted({k for c in cases if c.split != "hidden" for k in c.base})
        self._keys: dict[str, list[str]] = {}

    def _dict_block(self, cases, getter, name):
        if name not in self._keys:
            ks = set()
            for c in cases:
                d = getter(c)
                if d:
                    ks |= set(d)
            self._keys[name] = sorted(ks)
        keys = self._keys[name]
        X = np.full((len(cases), len(keys)), np.nan)
        for i, c in enumerate(cases):
            d = getter(c) or {}
            X[i] = [np.nan if d.get(k) is None else d[k] for k in keys]
        return X

    def block(self, name: str, cases: list[Case]) -> tuple[np.ndarray, np.ndarray]:
        n = len(cases)
        if name == "base":
            return base_matrix(cases, self.base_keys)[0], np.array([c.extra["std_cost"]
                                                                     for c in cases])
        if name.startswith("prog:"):
            prog_name = name[5:]
            prog = STATIC_PROGRAMS[prog_name]()
            names = prog.feature_names()
            X = np.full((n, len(names)), np.nan)
            cost = np.zeros(n)
            for i, c in enumerate(cases):
                ent = self.static.get(c.case_id, {}).get(prog_name)
                if ent:
                    X[i] = [np.nan if ent["features"].get(k) is None else ent["features"][k]
                            for k in names]
                    cost[i] = ent["cost"]
            return X, cost
        if name in ("raw", "fingerprint"):
            X = self._dict_block(cases, lambda c: (self.static.get(c.case_id, {}).get(name) or
                                                   {}).get("features"), name)
            cost = np.array([(self.static.get(c.case_id, {}).get(name) or {}).get("cost", np.nan)
                             for c in cases])
            return X, cost
        if name == "oracle_err":
            return self._dict_block(cases, lambda c: self.oracle.get(c.case_id), name), np.zeros(n)
        if name.startswith("evo:"):
            return self.ev.features(self.evolved[name[4:]], [c.case_id for c in cases])
        raise KeyError(name)

    def matrix(self, names: list[str], cases: list[Case]) -> tuple[np.ndarray, np.ndarray]:
        if not names:
            return np.zeros((len(cases), 0)), np.zeros(len(cases))
        blocks = [self.block(nm, cases) for nm in names]
        return np.hstack([b[0] for b in blocks]), np.sum([b[1] for b in blocks], axis=0)


def trajectory(scores: dict, cid: str, action: str) -> dict:
    return scores[cid][action]["0"]


def error_at(traj: dict, budget_cu: float) -> float:
    i = index_within_budget(traj, budget_cu)
    if i is None:
        return float("nan")
    return clean_err(traj["err"][i])


def time_to_threshold(traj: dict, budget_cu: float, tau: float) -> tuple[float, int]:
    """Actual continuation CU until the error is within ``tau``, censored at ``budget_cu``.

    A state past the budget cannot count as a hit, even when its nominal fraction looks early.
    """
    cu = np.asarray(traj["cu"], float)
    err = np.array([clean_err(e) for e in traj["err"]])
    hit = np.flatnonzero((err <= tau) & (cu <= float(budget_cu) + 1e-9))
    if len(hit):
        return float(cu[hit[0]]), 1
    return float(budget_cu), 0


def load_evolved(cfg: dict, store: Store) -> tuple[dict[str, Program], dict[str, str], dict]:
    main = cfg["dev_orders"][0]
    progs, notes, versions = {}, {}, {}
    for arm in cfg["evolution"]["arms"]:
        for kind in cfg["evolution"]["proposers"]:
            tag = f"{arm}_{kind}"
            rel = f"evolution/{tag}/{main}/evolution.json"
            if store.exists(rel):
                res = store.load(rel)
                progs[tag] = Program.from_dict(res["final"])
                notes[tag] = f"{kind} proposer, order {main}"
                versions[tag] = res["versions"]
    return progs, notes, versions


def choose(method: Method, bank: FeatureBank, train: list[Case], test: list[Case],
           store_scores: dict, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (action index per test case, diagnostic cost in CU per test case)."""
    Lte = loss_matrix(test)
    legal = ~np.isnan(Lte)
    n = len(test)
    if method.kind == "oracle":
        return np.nanargmin(Lte, axis=1), np.zeros(n)
    if method.kind == "fixed":
        a = ACTIONS.index(method.action)
        return np.where(legal[:, a], a, ACTIONS.index("KEEP")), np.zeros(n)
    if method.kind in ("trial", "residual_menu"):
        mech = cfg["budget"]["mechanism_cu"]
        frac = cfg["evaluation"]["trial_frac"] if method.kind == "trial" else 1.0
        p = cfg["budget"]["probe"]
        probe_cu = sum(p.values()) / cost_model(cfg).batch_points * cost_model(
            cfg).residual_cost_ratio
        choice, cost = np.zeros(n, int), np.zeros(n)
        trial_cu = frac * mech
        for i, c in enumerate(test):
            vals = np.full(len(ACTIONS), np.inf)
            spent: dict[int, float] = {}
            for a in np.where(legal[i])[0]:
                tr = trajectory(store_scores, c.case_id, ACTIONS[int(a)])
                limit = trial_cu if method.kind == "trial" else mech
                j = index_within_budget(tr, limit)
                spent[int(a)] = 0.0 if j is None else float(tr["cu"][j])
                v = None if j is None else tr["probe"][j]
                vals[a] = np.inf if v is None or not np.isfinite(v) else v
            choice[i] = int(np.argmin(vals))
            if method.kind == "trial":
                # The chosen action's trial is a prefix of its continuation, so only the
                # other actions are extra. Sum them; charging (n - 1) times the longest
                # trial bills work that was not done.
                extra = sum(v for a, v in spent.items() if a != choice[i])
                cost[i] = extra + len(spent) * probe_cu
        return choice, cost
    train_cases = train
    if method.train_prefix is not None:
        order = cfg["_main_order"]
        keep = set(order[: method.train_prefix * cfg["evolution"]["configs_per_stage"]])
        train_cases = [c for c in train if c.config_id in keep]
    Xtr, _ = bank.matrix(method.features, train_cases)
    Xte, cost = bank.matrix(method.features, test)
    head = HEADS[method.head]().fit(Xtr, loss_matrix(train_cases),
                                    np.array([c.config_id for c in train_cases]),
                                    np.array([c.family for c in train_cases]))
    return head.choose(Xte, legal, np.array([c.family for c in test])), cost


def run_evaluation(cfg: dict, store: Store) -> dict:
    plan = store.plan()
    scores = store.load("scores.json")
    public = build_cases(cfg, store, plan, scores, ("dev", "promotion"))
    hidden = build_cases(cfg, store, plan, scores, ("hidden",))
    cfg = {**cfg, "_main_order": plan["dev_orders"][cfg["dev_orders"][0]]}
    evolved, notes, versions = load_evolved(cfg, store)
    ev = ProgramEvaluator(public + hidden, model_loader(cfg, store), cost_model(cfg),
                          cfg["diagnostics"]["grid"], cfg["diagnostics"]["scan_level"])
    bank = FeatureBank(cfg, store, public + hidden, evolved, ev)
    b = cfg["budget"]
    mech, warm, total = b["mechanism_cu"], b["warmup_cu"], b["total_cu"]
    taus = cfg["evaluation"]["thresholds"]
    floor = cfg["evaluation"]["error_floor"]
    held = set(plan["held_out_families"])
    fp_cfgs = set(plan["fingerprint_configs"])
    pilot = pilot_checks(cfg, store, plan, scores, public)
    if not hidden:
        result = {"rows": [], "methods": [], "evolved_programs": {},
                  "budget": {"warmup_cu": warm, "mechanism_cu": mech, "total_cu": total,
                             "diag_cap_cu": b["diag_cap_cu"]},
                  "forward_transfer": {}, "path_sensitivity": {}, "pilot": pilot,
                  "hidden_cases": 0}
        store.save("evaluation/results.json", result)
        log.info("no hidden cases; wrote the development pilot only")
        return result
    Lh = loss_matrix(hidden)
    rows = []
    for m in method_registry(notes):
        test = [c for c in hidden if m.subset != "fingerprint" or c.config_id in fp_cfgs]
        if not test:
            continue
        idx = [hidden.index(c) for c in test]
        choice, cost = choose(m, bank, public, test, scores, cfg)
        reg = regrets(Lh[idx], choice)
        for i, c in enumerate(test):
            a = ACTIONS[int(choice[i])]
            tr = trajectory(scores, c.case_id, a)
            allowed_cu = max(0.0, mech - cost[i])
            err = error_at(tr, allowed_cu)
            t_cu, hit = time_to_threshold(tr, allowed_cu, taus.get(c.family, 1e-3))
            rows.append({
                "method": m.name, "case_id": c.case_id, "config_id": c.config_id,
                "family": c.family, "group": "held_out" if c.family in held else "in_family",
                "action": a, "regret": float(reg[i]), "diag_cu": float(cost[i]),
                "deploy_log_err": float(np.log10(err + floor)),
                "ttt_cu": warm + cost[i] + t_cu, "reached": hit,
                "deployable": m.deployable, "subset": m.subset,
            })
    result = {"rows": rows, "methods": [vars(m) for m in method_registry(notes)],
              "evolved_programs": {k: p.to_dict() for k, p in evolved.items()},
              "budget": {"warmup_cu": warm, "mechanism_cu": mech, "total_cu": total,
                         "diag_cap_cu": b["diag_cap_cu"]}}
    result["forward_transfer"] = forward_transfer(cfg, bank, public, hidden, versions)
    result["path_sensitivity"] = path_sensitivity(cfg, store, bank, public, hidden)
    result["pilot"] = pilot
    result["hidden_cases"] = len(hidden)
    store.save("evaluation/results.json", result)
    log.info("evaluated %d methods on %d hidden cases", len({r['method'] for r in rows}),
             len(hidden))
    return result


def _head_regret(bank, feats, train, test):
    Xtr, _ = bank.matrix(feats, train)
    Xte, _ = bank.matrix(feats, test)
    h = RidgeHead().fit(Xtr, loss_matrix(train), np.array([c.config_id for c in train]),
                        np.array([c.family for c in train]))
    Lte = loss_matrix(test)
    return regrets(Lte, h.choose(Xte, ~np.isnan(Lte), np.array([c.family for c in test])))


def forward_transfer(cfg, bank: FeatureBank, public, hidden, versions) -> dict:
    """Hidden regret of each stage's frozen program, with the head trained on that stage's
    development prefix (fixed continuation budget; reuses the full menu)."""
    out = {}
    order = cfg["_main_order"]
    groups = np.array([c.config_id for c in hidden])
    fams = np.array([c.family for c in hidden])
    for tag, vs in versions.items():
        curve = []
        for v in vs:
            keep = set(order[: v["n_dev_configs"]])
            train = [c for c in public if c.split == "dev" and c.config_id in keep]
            prog = Program.from_dict(v["incumbent"])
            bank.evolved[f"_v{v['stage']}_{tag}"] = prog
            reg = _head_regret(bank, ["base", f"evo:_v{v['stage']}_{tag}"], train, hidden)
            by_family = {f: float(stats.per_config(reg[fams == f], groups[fams == f])[1].mean())
                         for f in np.unique(fams)}
            curve.append({"stage": v["stage"], "n_dev_configs": len(keep),
                          "regret": float(stats.per_config(reg, groups)[1].mean()),
                          "by_family": by_family})
        out[tag] = curve
    return out


def path_sensitivity(cfg, store: Store, bank: FeatureBank, public, hidden) -> dict:
    out = {}
    groups = np.array([c.config_id for c in hidden])
    for arm in cfg["evolution"]["arms"]:
        for kind in cfg["evolution"]["proposers"]:
            for order in cfg["dev_orders"]:
                rel = f"evolution/{arm}_{kind}/{order}/evolution.json"
                if not store.exists(rel):
                    continue
                tag = f"_order_{arm}_{kind}_{order}"
                bank.evolved[tag] = Program.from_dict(store.load(rel)["final"])
                reg = _head_regret(bank, ["base", f"evo:{tag}"], public, hidden)
                out[f"{arm}_{kind}/{order}"] = float(stats.per_config(reg, groups)[1].mean())
    return out


def _columns(rows: list[dict], keys: list[str]) -> np.ndarray:
    x = np.full((len(rows), len(keys)), np.nan)
    for i, row in enumerate(rows):
        for j, key in enumerate(keys):
            value = row.get(key)
            x[i, j] = np.nan if value is None else float(value)
    return x


def _cv_gain(make, x_new, x_base, losses, groups, families, n_boot: int) -> dict:
    new = grouped_cv(make, x_new, losses, groups, families)
    base = grouped_cv(make, x_base, losses, groups, families)
    gain = feature_gain(new.regret, base.regret, groups, n_boot)
    gain["new_regret"] = new.by_group_mean(groups)
    gain["base_regret"] = base.by_group_mean(groups)
    return gain


def information_ceiling(cfg, store: Store, dev: list[Case]) -> dict:
    """Development-set grouped CV for H0 and for fixed physics measurements versus logs.

    The oracle block is the coarse warm-up error image written by ``error_field_features``
    (an n by n log-RMS summary plus one scalar), not the error field itself. A negative
    result on that summary does not show that error information has no value.
    """
    info = {
        "available": False,
        "representation": None,
        "caveat": ("误差场 oracle 用的是预热时刻误差的粗网格对数摘要，预测头只有岭回归，"
                   "树模型只作对照。这项检验没看到收益，只说明这种读法没看到收益；"
                   "要否定“误差信息能降低修复遗憾”，还需要更细的误差表征和更强的预测头"
                   "仍然没有收益。"),
    }
    if len({c.config_id for c in dev}) < 2:
        info["reason"] = "开发集独立配置少于 2 个，做不了分组交叉验证"
        return info
    oracle = store.load("features/oracle.json") if store.exists("features/oracle.json") else {}
    if any(c.case_id not in oracle for c in dev):
        info["reason"] = "缺少预热误差摘要 features/oracle.json"
        return info
    base_keys = sorted({k for c in dev for k in c.base})
    x_logs = _columns([c.base for c in dev], base_keys)
    sample = oracle[dev[0].case_id]
    grid = [int(k.split("_")[-2]) for k in sample if k.startswith("oracle_e_")]
    n_grid = (max(grid) + 1) if grid else None
    info["representation"] = (f"{n_grid}×{n_grid} 对数误差摘要加一个误差幅度"
                              if n_grid else "误差摘要")
    okeys = sorted({k for c in dev for k in oracle[c.case_id]})
    x_oracle = np.hstack([x_logs, _columns([oracle[c.case_id] for c in dev], okeys)])
    losses = loss_matrix(dev)
    groups = np.array([c.config_id for c in dev])
    families = np.array([c.family for c in dev])
    n_boot = cfg["evaluation"]["n_boot"]
    heads = {"ridge": RidgeHead, "trees": TreeHead}
    info["h0_oracle_vs_logs"] = {name: _cv_gain(make, x_oracle, x_logs, losses, groups,
                                                families, n_boot)
                                 for name, make in heads.items()}
    phys_rows, raw_rows = [], []
    for c in dev:
        rel = f"features/{c.case_id}.json"
        if not store.exists(rel):
            info["reason"] = f"缺少 {rel}，固定物理测量还不能和日志比较"
            info["available"] = True
            return info
        saved = store.load(rel)
        phys = (saved.get("fixed_phys") or {}).get("features")
        raw = (saved.get("raw") or {}).get("features")
        if not phys or not raw:
            info["reason"] = f"{rel} 里没有 fixed_phys 或 raw"
            info["available"] = True
            return info
        phys_rows.append(phys)
        raw_rows.append(raw)
    pkeys = sorted({k for row in phys_rows for k in row})
    rkeys = sorted({k for row in raw_rows for k in row})
    x_phys = np.hstack([x_logs, _columns(phys_rows, pkeys)])
    x_raw = np.hstack([x_logs, _columns(raw_rows, rkeys)])
    # The pre-registered head is ridge, the same head the logs and the oracle use.
    info["physics_vs_logs"] = _cv_gain(RidgeHead, x_phys, x_logs, losses, groups, families,
                                       n_boot)
    info["physics_vs_raw"] = _cv_gain(RidgeHead, x_phys, x_raw, losses, groups, families, n_boot)
    info["available"] = True
    info["primary_head"] = "ridge"
    return info


def pilot_checks(cfg, store: Store, plan, scores, public: list[Case]) -> dict:
    """Decision node 1 (is there a decision gap?), label noise, and variance components."""
    dev = [c for c in public if c.split == "dev"]
    if not dev:
        return {}
    L = loss_matrix(dev)
    gap = L[:, ACTIONS.index("KEEP")] - np.nanmin(L, axis=1)
    best = np.nanargmin(L, axis=1)
    tie = cfg["evaluation"]["tie_tol"]
    bf = BestFixed().fit(None, L, None)
    best_fixed = int(np.argmin(bf.mean))
    noise = []
    floor = cfg["evaluation"]["error_floor"]
    mech = cfg["budget"]["mechanism_cu"]
    for c in dev:
        for reps in scores.get(c.case_id, {}).values():
            if len(reps) >= 2:
                vals = []
                for r in reps.values():
                    i = index_within_budget(r, mech)
                    if i is not None:
                        vals.append(np.log10(clean_err(r["err"][i]) + floor))
                if len(vals) >= 2:
                    noise.append(float(np.std(vals, ddof=1)))
    groups = np.array([c.config_id for c in dev])
    reg_bf = L[:, best_fixed] - np.nanmin(L, axis=1)
    vc = stats.variance_components(reg_bf, groups)
    designs = {}
    if np.isfinite(vc["between"]):
        for n_cfg, n_seed in [(6, 3), (10, 2), (12, 2), (20, 1)]:
            designs[f"{n_cfg}x{n_seed}"] = stats.ci_halfwidth(vc["between"], vc["within"], n_cfg,
                                                              n_seed)
    out = {
        "keep_gap_mean": float(np.mean(gap)),
        "keep_gap_quantiles": np.quantile(gap, [0.25, 0.5, 0.75, 0.9]).tolist(),
        "frac_cases_beating_keep_by_tie_tol": float(np.mean(gap > tie)),
        "best_action_counts": {ACTIONS[a]: int(np.sum(best == a)) for a in range(len(ACTIONS))},
        "best_fixed_action": ACTIONS[best_fixed],
        "best_fixed_regret": float(np.mean(reg_bf)),
        "label_noise_sd": float(np.sqrt(np.mean(np.square(noise)))) if noise else None,
        "n_replicated_runs": len(noise),
        "variance_components_best_fixed_regret": vc,
        "ci_halfwidth_by_design": designs,
        "dominant_action_warning": bool(np.max(np.bincount(best, minlength=len(ACTIONS)))
                                        > 0.7 * len(best)),
    }
    out["information"] = information_ceiling(cfg, store, dev)
    out["gates"] = {
        "node1": node1_gate(out, cfg["evaluation"]["tie_tol"]),
        "node2": node2_gate(out["information"]),
    }
    n1 = out["gates"]["node1"]["pass"]
    n2 = out["gates"]["node2"]["physics_vs_logs"]["pass"]
    out["gates"]["continue_to_evolution"] = bool(n1 and n2)
    if n1 and n2:
        nxt = ("节点一和节点二都通过：动作收益可以区分，固定物理测量在开发集上的选择遗憾低于"
               "标准日志。可以做完整的程序进化和隐藏评测。")
    else:
        missing = []
        if not n1:
            missing.append("节点一（动作收益还不能稳定区分）")
        if not n2:
            missing.append("节点二（固定物理测量还没有低于标准日志）")
        nxt = "先不要做完整的程序进化。" + "、".join(missing) + "。"
    out["gates"]["continue_sentence"] = nxt
    return out


PRIMARY_BASELINES = ("keep", "best_fixed_global")


def summarize(result: dict, cfg: dict) -> dict:
    rows = result["rows"]
    methods = sorted({r["method"] for r in rows})
    n_boot = cfg["evaluation"]["n_boot"]
    total = result["budget"]["total_cu"]
    summary = {}

    def sel(m, group=None, subset_ok=True):
        return [r for r in rows if r["method"] == m and (group is None or r["group"] == group)
                and (subset_ok or r["subset"] is None)]

    for m in methods:
        rs = sel(m)
        g = [r["config_id"] for r in rs]
        _, reg = stats.per_config([r["regret"] for r in rs], g)
        _, dle = stats.per_config([r["deploy_log_err"] for r in rs], g)
        times = [r["ttt_cu"] for r in rs]
        ev = [r["reached"] for r in rs]
        entry = {
            "n_configs": len(set(g)), "regret": float(reg.mean()),
            "regret_ci": list(stats.bootstrap_ci(reg, n_boot)),
            "deploy_log_err": float(dle.mean()),
            "success_rate": float(np.mean(ev)),
            "rmst_cu": stats.rmst(times, ev, total),
            "diag_cu": float(np.mean([r["diag_cu"] for r in rs])),
            "diag_frac": float(np.mean([r["diag_cu"] for r in rs]) / total),
            "deployable": rs[0]["deployable"], "subset": rs[0]["subset"],
            "actions": {a: sum(r["action"] == a for r in rs) for a in ACTIONS},
        }
        for grp in ("in_family", "held_out"):
            rg = sel(m, grp)
            if rg:
                _, rr = stats.per_config([r["regret"] for r in rg], [r["config_id"] for r in rg])
                entry[f"regret_{grp}"] = float(rr.mean())
        summary[m] = entry

    def paired(a, b, key):
        ra = {r["case_id"]: r for r in sel(a)}
        rb = {r["case_id"]: r for r in sel(b)}
        common = sorted(set(ra) & set(rb))
        if not common:
            return None
        return stats.paired_effect([ra[k][key] for k in common], [rb[k][key] for k in common],
                                   [ra[k]["config_id"] for k in common], n_boot)

    main = "diagfid" if "diagfid" in summary else "evolved_phys_search"
    comparisons = {}
    for other in ["keep", "best_fixed_global", "best_fixed_family", "logs_head",
                  "raw_ranker_ridge", "raw_ranker_trees", "fixed_phys", "dual_basis",
                  "evolved_phys_search", "evolved_plain_llm", "evolved_plain_search",
                  "policy_evolution", "trial_select", "fingerprint"]:
        if other in summary and other != main:
            comparisons[other] = {"deploy_log_err": paired(main, other, "deploy_log_err"),
                                  "regret": paired(main, other, "regret")}
    ps = {k: v["deploy_log_err"]["p"] for k, v in comparisons.items() if v["deploy_log_err"]}
    adj = stats.holm(ps)
    for k, v in comparisons.items():
        if v["deploy_log_err"]:
            v["deploy_log_err"]["p_holm"] = adj[k]
    # pre-registered primary endpoint (proposal v2.1 §9.1): deployed log error against KEEP and
    # the development-best fixed action on all hidden configurations, Holm within this pair
    primary = {k: comparisons[k]["deploy_log_err"] for k in PRIMARY_BASELINES
               if k in comparisons and comparisons[k]["deploy_log_err"]}
    adj_primary = stats.holm({k: v["p"] for k, v in primary.items()})
    primary = {k: {**v, "p_holm": adj_primary[k]} for k, v in primary.items()}
    out = {"methods": summary, "main_method": main, "primary_endpoint": primary,
           "comparisons_vs_main": comparisons,
           "effect_target": effect_target(primary, main)}
    cells = {"fixed_plain": "fixed_plain", "fixed_phys": "fixed_phys",
             "evo_plain": "evolved_plain_llm" if "evolved_plain_llm" in summary
             else "evolved_plain_search", "evo_phys": main}
    if all(v in summary for v in cells.values()):
        by = {k: {r["case_id"]: r for r in sel(v)} for k, v in cells.items()}
        common = sorted(set.intersection(*[set(d) for d in by.values()]))
        for key in ("regret", "deploy_log_err"):
            out[f"interaction_2x2_{key}"] = stats.interaction_2x2(
                *[[by[k][cid][key] for cid in common] for k in
                  ("fixed_plain", "fixed_phys", "evo_plain", "evo_phys")],
                [by["fixed_phys"][cid]["config_id"] for cid in common], n_boot)
        out["interaction_cells"] = cells
    return out


def run_pilot(cfg: dict, store: Store) -> dict:
    """Node 1 and node 2 from the development split alone. No hidden cases, no evolution."""
    plan = store.plan()
    if not store.exists("scores.json"):
        raise RuntimeError("没有 scores.json。先导需要开发集的菜单评分。")
    scores = store.load("scores.json")
    dev = build_cases(cfg, store, plan, scores, ("dev",))
    pilot = pilot_checks(cfg, store, plan, scores, dev)
    if not pilot:
        raise RuntimeError("开发集没有已评分的案例，无法做节点一和节点二。")
    store.save("evaluation/pilot.json", pilot)
    from diagfid.analysis.report import write_pilot

    store.write_text("report/pilot.md", write_pilot(pilot, cfg))
    log.info("pilot: node1=%s node2=%s", pilot["gates"]["node1"]["pass"],
             pilot["gates"]["node2"]["physics_vs_logs"]["pass"])
    return pilot
