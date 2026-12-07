"""Experiment stages. Each stage reads the previous stages' files and is resumable.

plan -> warmup -> menu -> score -> features -> evolve -> evaluate -> report
"""

from __future__ import annotations

import logging
import time

import numpy as np
import torch

from diagfid.diagnostics.dsl import Limits
from diagfid.diagnostics.fields import FieldCache
from diagfid.diagnostics.fingerprint import fingerprint_features
from diagfid.diagnostics.interpreter import CostModel, Interpreter
from diagfid.diagnostics.library import dual_basis, fixed_library
from diagfid.diagnostics.quadrature import CellGrid
from diagfid.diagnostics.raw_field import raw_field_features
from diagfid.diagnostics.standard_logs import standard_features
from diagfid.evolution.evaluator import Case
from diagfid.experiments.config import config_fingerprint, require_compatible
from diagfid.experiments.provenance import (
    code_hashes,
    evolution_stamp,
    features_stamp,
    git_info,
    prompt_sha256,
    score_stamp,
    write_manifest,
)
from diagfid.experiments.splits import cases, make_plan, shard
from diagfid.experiments.store import Store
from diagfid.pdes import make_problem
from diagfid.pinn.trainer import Trainer
from diagfid.repair.actions import apply_action, legal_actions
from diagfid.utils.seeding import derive_seed, torch_generator

log = logging.getLogger("diagfid")

STATIC_PROGRAMS = {
    "fixed_phys": lambda: fixed_library("phys"),
    "fixed_plain": lambda: fixed_library("plain"),
    "dual_phys": lambda: dual_basis("phys"),
}


def cost_model(cfg: dict) -> CostModel:
    d = cfg["diagnostics"]
    batch = cfg["train"].get("batch", {}).get("interior", 4096)
    return CostModel(batch, d["residual_cost_ratio"], d["initial_cost_ratio"])


def cell_grid(cfg: dict, domain) -> CellGrid:
    g = cfg["diagnostics"]["grid"]
    return CellGrid(domain, g.get("cells_per_dim"), g.get("nodes"))


def device(cfg: dict) -> str:
    return cfg["train"].get("device", "cpu")


# ------------------------------------------------------------------------------------- plan
def stage_plan(cfg: dict, store: Store) -> dict:
    require_compatible(cfg, store.root)
    if store.exists("plan.json"):
        plan = store.plan()
        write_manifest(store.root, cfg)
        store.dump_config(cfg)
        log.info("plan exists (%d configurations), config fingerprint %s",
                 len(plan["configs"]), plan.get("config_fingerprint", "legacy"))
        return plan
    plan = make_plan(cfg)
    plan["config_fingerprint"] = config_fingerprint(cfg)
    # Write the manifest and config before the plan so a crash cannot leave an unchecked plan.
    write_manifest(store.root, cfg)
    store.dump_config(cfg)
    store.save("plan.json", plan)
    log.info("planned %d configurations, %d cases", len(plan["configs"]), len(cases(plan)))
    return plan


# ----------------------------------------------------------------------------------- warmup
def stage_warmup(cfg: dict, store: Store, shard_spec: str | None = None,
                  splits: tuple[str, ...] | None = None) -> None:
    plan = store.plan()
    selected = cases(plan) if splits is None else cases(plan, splits)
    for case in shard(selected, shard_spec):
        cid = case["case_id"]
        if store.exists(f"warmup/{cid}.json") and store.snapshot_path(cid).exists():
            continue
        t0 = time.time()
        problem = make_problem(case["family"], case["params"])
        tr = Trainer(problem, cfg["train"], case["seed"])
        tr.train(cfg["budget"]["warmup_cu"])
        std, std_cost = standard_features(tr, cfg["diagnostics"]["probe_n"])
        store.save_snapshot(cid, tr.snapshot())
        store.save(f"warmup/{cid}.json", {
            "case": case, "cu": tr.cu, "wall": tr.wall, "steps": tr.step_count,
            "std": std, "std_cost": std_cost, "legal": legal_actions(tr, cfg["actions"]),
            "last_terms": tr.last_terms,
        })
        log.info("warmup %s: %.0f CU, %.1fs, res=%.2e", cid, tr.cu, time.time() - t0,
                 tr.last_terms.get("res", float("nan")))


# ------------------------------------------------------------------------------------- menu
def scoring_points(cfg: dict, family: str, params: dict, dtype) -> torch.Tensor:
    from diagfid.reference.references import scoring_axes

    axes = scoring_axes(family, params, cfg["reference"]["grids"].get(family))
    mesh = np.meshgrid(*axes, indexing="ij")
    return torch.tensor(np.stack([m.reshape(-1) for m in mesh], axis=1), dtype=dtype)


def probe_batch(problem, cfg: dict, seed: int, dtype, dev) -> dict:
    p = cfg["budget"]["probe"]
    g = torch_generator(derive_seed(seed, "menu-probe"))
    return {"interior": problem.sample_interior(p["interior"], g, dtype, dev),
            "boundary": problem.sample_boundary(p["boundary"], g, dtype, dev),
            "periodic": problem.sample_periodic(p["periodic"], g, dtype, dev),
            "initial": problem.sample_initial(p["initial"], g, dtype, dev)}


def probe_losses(tr: Trainer, batch: dict) -> dict[str, float]:
    terms, _ = tr.problem.loss_terms(tr.model, batch, tr.model.exact_periodic)
    return {k: float(v.detach()) for k, v in terms.items()}


def predict(model, P: torch.Tensor, chunk: int = 32768) -> np.ndarray:
    with torch.no_grad():
        return torch.cat([model(P[i:i + chunk]) for i in range(0, len(P), chunk)]).cpu().numpy()


def stage_menu(cfg: dict, store: Store, shard_spec: str | None = None,
                splits: tuple[str, ...] | None = None) -> None:
    plan = store.plan()
    b = cfg["budget"]
    mech = b["mechanism_cu"]
    fracs = sorted(set(b["checkpoints"]) | {1.0})
    replicated = set(plan["replicated"])
    selected = cases(plan) if splits is None else cases(plan, splits)
    for case in shard(selected, shard_spec):
        cid = case["case_id"]
        info = store.warmup_info(cid)
        n_rep = b["replicates"]["n"] if case["config_id"] in replicated else 1
        todo = [(a, r) for a in info["legal"] for r in range(n_rep)
                if not store.menu_done(cid, a, r)]
        if not todo:
            continue
        snap = store.load_snapshot(cid)
        problem = make_problem(case["family"], case["params"])
        dtype = getattr(torch, snap["cfg"]["dtype"])
        dev = device(cfg)
        P = scoring_points(cfg, case["family"], case["params"], dtype).to(dev)
        probe = probe_batch(problem, cfg, case["seed"], dtype, dev)
        for action, rep in todo:
            t0 = time.time()
            tr = Trainer.from_snapshot(problem, snap, dev)
            apply_action(tr, action, cfg["actions"],
                         continuation_seed=derive_seed(case["seed"], "continuation", rep))
            cu0, wall0, step0 = tr.cu, tr.wall, tr.step_count
            records, preds = [], []

            def record(t: Trainer, consumed: float, _r=records, _p=preds, wall0=wall0,
                       step0=step0, P=P, probe=probe):
                if _r and abs(_r[-1]["cu"] - consumed) <= 1e-9:
                    return
                _p.append(predict(t.model, P))
                _r.append({"frac": consumed / mech, "cu": consumed, "wall": t.wall - wall0,
                           "steps": t.step_count - step0, "train_terms": dict(t.last_terms),
                           "probe_terms": probe_losses(t, probe)})

            # cu 0 is the decision-time state. A budget smaller than one step still has a legal
            # state, and deployment that spends its whole continuation on diagnostics reads it.
            record(tr, 0.0)
            tr.train(mech, checkpoints=[f * mech for f in fracs], on_checkpoint=record)
            record(tr, tr.cu - cu0)
            meta = {"case_id": cid, "action": action, "rep": rep, "records": records,
                    "flops_ratio": tr.flops_ratio, "seconds": time.time() - t0}
            store.save_menu(cid, action, rep, meta, np.stack(preds))
            log.info("menu %s %s r%d: %.1fs, final probe res=%.2e", cid, action, rep,
                     time.time() - t0, records[-1]["probe_terms"].get("res", float("nan")))


# ------------------------------------------------------------------------------------ score
def stage_score(cfg: dict, store: Store, splits: tuple[str, ...] | None = None) -> None:
    """The only stage that touches reference solutions."""
    from diagfid.reference.references import load_or_build

    plan = store.plan()
    sstamp = score_stamp(cfg)
    saved_stamp = (store.load("refs/_stamp.json").get("stamp")
                   if store.exists("refs/_stamp.json") else None)
    if saved_stamp != sstamp:
        if saved_stamp is not None or store.exists("scores.json"):
            log.info("invalidating stale scores/references (stamp %s -> %s)", saved_stamp, sstamp)
        refs_dir = store.root / "refs"
        if refs_dir.exists():
            for p in refs_dir.glob("*.npz"):
                p.unlink(missing_ok=True)
        for rel in ("scores.json", "refs/info.json", "features/oracle.json"):
            (store.root / rel).unlink(missing_ok=True)
        store.save("refs/_stamp.json", {"stamp": sstamp})
    scores = store.load("scores.json") if store.exists("scores.json") else {}
    ref_info = store.load("refs/info.json") if store.exists("refs/info.json") else {}
    oracle = store.load("features/oracle.json") if store.exists("features/oracle.json") else {}
    configs = [c for c in plan["configs"] if splits is None or c["split"] in splits]
    for c in configs:
        fam, params = c["family"], c["params"]
        ref = load_or_build(fam, params, store.path("refs", f"{c['config_id']}.npz"),
                            cfg["reference"]["grids"].get(fam))
        u_ref = ref.values.reshape(-1)
        ref_norm = float(np.linalg.norm(u_ref))
        ref_info[c["config_id"]] = {"accuracy": ref.accuracy, "method": ref.method}
        for case in [x for x in cases(plan) if x["config_id"] == c["config_id"]]:
            cid = case["case_id"]
            entry = scores.setdefault(cid, {})
            for action, rep in store.menu_runs(cid):
                if str(rep) in entry.get(action, {}):
                    continue
                jp, npz = store.menu_paths(cid, action, rep)
                meta = store.load(str(jp.relative_to(store.root)))
                preds = np.load(npz)["preds"].astype(np.float64)
                err = np.linalg.norm(preds - u_ref[None], axis=1) / ref_norm
                entry.setdefault(action, {})[str(rep)] = {
                    "frac": [r["frac"] for r in meta["records"]],
                    "cu": [r["cu"] for r in meta["records"]],
                    "wall": [r["wall"] for r in meta["records"]],
                    "err": err.tolist(),
                    "probe": [sum(r["probe_terms"].values()) for r in meta["records"]],
                    "probe_res": [r["probe_terms"].get("res") for r in meta["records"]],
                }
            if cid not in oracle and store.snapshot_path(cid).exists():
                oracle[cid] = error_field_features(cfg, store, case, ref, u_ref, ref_norm)
    store.save("scores.json", scores)
    store.save("refs/info.json", ref_info)
    store.save("features/oracle.json", oracle)
    write_manifest(store.root, cfg)
    log.info("scored %d cases", len(scores))


def error_field_features(cfg, store, case, ref, u_ref, ref_norm, n: int = 8) -> dict:
    """Analysis-only oracle: the true warm-up error field on a coarse canonical image."""
    snap = store.load_snapshot(case["case_id"])
    problem = make_problem(case["family"], case["params"])
    tr = Trainer.from_snapshot(problem, snap, "cpu")
    P = torch.tensor(ref.points(), dtype=getattr(torch, snap["cfg"]["dtype"]))
    e = predict(tr.model, P) - u_ref
    xi = problem.domain.to_unit(P).numpy()
    sp = list(problem.domain.spatial_indices)
    a = sp[0]
    bdim = problem.domain.time_index if problem.domain.time_index is not None else sp[1]
    ia = np.minimum((xi[:, a] * n).astype(int), n - 1)
    ib = np.minimum((xi[:, bdim] * n).astype(int), n - 1)
    feats = {"oracle_log_err": float(np.log10(np.linalg.norm(e) / ref_norm + 1e-14))}
    scale = ref_norm / np.sqrt(len(u_ref))
    for i in range(n):
        for j in range(n):
            m = (ia == i) & (ib == j)
            rms = float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else float("nan")
            feats[f"oracle_e_{i}_{j}"] = float(np.log10(rms / scale + 1e-14))
    return feats


# --------------------------------------------------------------------------------- features
def stage_features(cfg: dict, store: Store, shard_spec: str | None = None,
                   splits: tuple[str, ...] | None = None) -> None:
    plan = store.plan()
    fp = set(plan["fingerprint_configs"])
    cm = cost_model(cfg)
    fstamp = features_stamp(cfg)
    selected = cases(plan) if splits is None else cases(plan, splits)
    for case in shard(selected, shard_spec):
        cid = case["case_id"]
        rel = f"features/{cid}.json"
        if store.exists(rel) and store.load(rel).get("_stamp") == fstamp:
            continue
        snap = store.load_snapshot(cid)
        problem = make_problem(case["family"], case["params"])
        tr = Trainer.from_snapshot(problem, snap, device(cfg))
        cache = FieldCache(problem, tr.model, cell_grid(cfg, problem.domain), tr.dtype, tr.device)
        interp = Interpreter(cache, cm, cfg["diagnostics"]["scan_level"])
        out: dict = {"_stamp": fstamp}
        for name, make in STATIC_PROGRAMS.items():
            res = interp.run(make())
            out[name] = {"features": res.features, "cost": res.cost_cu}
        raw, rc = raw_field_features(tr, cfg["diagnostics"]["raw_field_n"])
        out["raw"] = {"features": raw, "cost": rc}
        if case["split"] != "hidden" or case["config_id"] in fp:
            f, c = fingerprint_features(tr)
            out["fingerprint"] = {"features": f, "cost": c}
        store.save(rel, out)
        log.info("features %s", cid)


# ------------------------------------------------------------------------------ case data
def nan_dict(d: dict) -> dict[str, float]:
    """JSON stores NaN as null; restore it."""
    return {k: float("nan") if v is None else float(v) for k, v in d.items()}


MAX_ERR = 10.0


def clean_err(e) -> float:
    """Diverged runs (NaN predictions) count as failures with a capped error."""
    return MAX_ERR if e is None or not np.isfinite(e) else min(float(e), MAX_ERR)


def index_within_budget(traj: dict, budget_cu: float) -> int | None:
    """Last saved state whose actual consumed CU is within the budget.

    Nominal checkpoint fractions are not used. A state recorded when a step jumped past a
    requested fraction stays ineligible for every budget below its real CU.
    """
    if "cu" not in traj:
        raise KeyError("trajectory has no actual cu; refusing to select by nominal fraction")
    cu = np.asarray(traj["cu"], float)
    ok = np.flatnonzero(cu <= float(budget_cu) + 1e-9)
    if len(ok) == 0:
        return None
    return int(ok[-1])


def label(scores_case: dict, action: str, floor: float, budget_cu: float) -> float:
    reps = scores_case.get(action)
    if not reps:
        return float("nan")
    vals = []
    for r in reps.values():
        i = index_within_budget(r, budget_cu)
        if i is None:
            continue
        vals.append(np.log10(clean_err(r["err"][i]) + floor))
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def build_cases(cfg: dict, store: Store, plan: dict, scores: dict, splits) -> list[Case]:
    from diagfid import ACTIONS

    floor = cfg["evaluation"]["error_floor"]
    budget_cu = cfg["budget"]["mechanism_cu"]
    out = []
    for case in cases(plan, splits):
        cid = case["case_id"]
        if cid not in scores:
            continue
        info = store.warmup_info(cid)
        out.append(Case(
            case_id=cid, config_id=case["config_id"], family=case["family"],
            split=case["split"], seed=case["seed"], base=nan_dict(info["std"]),
            losses={a: label(scores[cid], a, floor, budget_cu) for a in ACTIONS
                    if a in info["legal"]},
            extra={"std_cost": info["std_cost"], "params": case["params"]},
        ))
    return out


def model_loader(cfg: dict, store: Store):
    def load(case: Case):
        snap = store.load_snapshot(case.case_id)
        problem = make_problem(case.family, case.extra["params"])
        tr = Trainer.from_snapshot(problem, snap, device(cfg))
        tr.model.eval()
        return problem, tr.model, tr.dtype, tr.device

    return load


def family_grids(cfg: dict, plan: dict) -> dict:
    out = {}
    for c in plan["configs"]:
        if c["family"] not in out:
            out[c["family"]] = cell_grid(cfg, make_problem(c["family"], c["params"]).domain)
    return out


# ----------------------------------------------------------------------------------- evolve
def make_proposer(kind: str, arm: str, cfg: dict, store: Store, plan: dict, seed: int):
    from diagfid.evolution.llm import LLMClient
    from diagfid.evolution.proposers import LLMProposer, MutationProposer, make_cost_check

    limits = Limits(projections=(arm,))
    cap = cfg["budget"]["diag_cap_cu"]
    check = make_cost_check(family_grids(cfg, plan), cost_model(cfg), cap,
                            cfg["diagnostics"]["scan_level"])
    if kind == "mutation":
        return MutationProposer(limits, seed=seed, cost_check=check)
    llm_cfg = cfg["evolution"]["llm"]
    client = LLMClient(model=llm_cfg.get("model"), temperature=llm_cfg.get("temperature", 0.7),
                       cache_path=store.path("evolution", "llm_cache.jsonl"))
    if not client.available():
        return None
    return LLMProposer(limits, client, cap, seed=seed, cost_check=check)


def _run_evolve_collection(
    cfg: dict,
    store: Store,
    root_subdir: str,
    n_stages: int,
    arms,
    proposers,
    orders,
    require_llm: bool = False,
) -> dict:
    from diagfid.evolution.evaluator import ProgramEvaluator
    from diagfid.evolution.loop import EvolutionConfig, evolve

    plan = store.plan()
    scores = store.load("scores.json")
    dev = build_cases(cfg, store, plan, scores, ("dev",))
    promo = build_cases(cfg, store, plan, scores, ("promotion",))
    base_keys = sorted({k for c in dev for k in c.base})
    ev = ProgramEvaluator(dev + promo, model_loader(cfg, store), cost_model(cfg),
                          cfg["diagnostics"]["grid"], cfg["diagnostics"]["scan_level"])
    ecfg_d = {
        "n_stages": n_stages,
        "configs_per_stage": cfg["evolution"]["configs_per_stage"],
        "candidates_per_stage": cfg["evolution"]["candidates_per_stage"],
        "population": cfg["evolution"]["population"],
        "head": cfg["evolution"].get("head", "ridge"),
        "head_kw": dict(cfg["evolution"].get("head_kw") or {}),
        "promotion": cfg["evolution"]["promotion"],
    }
    status_rel = f"{root_subdir}/status.json"
    status = store.load(status_rel) if store.exists(status_rel) else {}
    p_sha = prompt_sha256()
    ch = code_hashes()
    git = git_info()
    llm_manifest: dict = {}

    for arm in arms or cfg["evolution"]["arms"]:
        for kind in proposers or cfg["evolution"]["proposers"]:
            for order in orders or cfg["dev_orders"]:
                tag = f"{arm}_{kind}/{order}"
                prop = make_proposer(kind, arm, cfg, store, plan,
                                     derive_seed(cfg["seed"], "evolve", arm, kind, order))
                if prop is None:
                    msg = "skipped: LLM not configured (DIAGFID_LLM_API_KEY/MODEL)"
                    if require_llm:
                        raise RuntimeError(
                            f"{tag}: 正式实验要求启用语言模型提议器（--require-llm），"
                            "但未配置 DIAGFID_LLM_MODEL 和 API key。")
                    status[tag] = msg
                    log.warning("skip %s: LLM not configured", tag)
                    continue
                llm_client = getattr(prop, "client", None)
                llm_model = getattr(llm_client, "model", None) if kind == "llm" else None
                estamp = evolution_stamp(cfg, arm, kind, n_stages=n_stages,
                                         llm_model=llm_model, prompt_hash=p_sha)
                evo_rel = f"{root_subdir}/{tag}/evolution.json"
                if store.exists(evo_rel) and store.load(evo_rel).get("stamp") == estamp:
                    continue
                out_dir = store.root / root_subdir / f"{arm}_{kind}" / order
                if out_dir.exists():
                    for stale in out_dir.glob("stage_*.json"):
                        stale.unlink(missing_ok=True)
                    (out_dir / "evolution.json").unlink(missing_ok=True)
                prov = {
                    "arm": arm,
                    "proposer": kind,
                    "order": order,
                    "head": ecfg_d["head"],
                    "head_kw": ecfg_d["head_kw"],
                    "llm_model": llm_model,
                    "llm_base_url": (getattr(llm_client, "base_url", None)
                                     if kind == "llm" else None),
                    "prompt_sha256": p_sha if kind == "llm" else None,
                    "code_hashes": ch,
                    "git": git,
                }
                t0, runs0 = time.time(), ev.n_program_runs
                evolve(ev, dev, plan["dev_orders"][order], promo, fixed_library(arm), prop,
                       base_keys, EvolutionConfig.from_dict(ecfg_d), out_dir,
                       meta={"stamp": estamp, "provenance": prov})
                llm_log = getattr(llm_client, "log", [])
                fresh = [x for x in llm_log if not x["cached"]]
                status[tag] = {
                    "stamp": estamp,
                    "head": ecfg_d["head"],
                    "llm_model": llm_model,
                    "prompt_sha256": p_sha if kind == "llm" else None,
                    "seconds": time.time() - t0,
                    "llm_calls": len(llm_log),
                    "llm_uncached": len(fresh),
                    "llm_prompt_tokens": sum(x["usage"].get("prompt_tokens", 0) for x in fresh),
                    "llm_completion_tokens": sum(x["usage"].get("completion_tokens", 0)
                                                 for x in fresh),
                    "program_runs": ev.n_program_runs - runs0,
                }
                if kind == "llm":
                    llm_manifest[f"{root_subdir}/{tag}"] = {
                        "model": llm_model,
                        "base_url": getattr(llm_client, "base_url", None),
                        "prompt_sha256": p_sha,
                        "stamp": estamp,
                    }
                log.info("evolved %s (%s) in %.1fs", tag, root_subdir, time.time() - t0)
    store.save(status_rel, status)
    write_manifest(store.root, cfg, llm_update=llm_manifest or None)
    store.dump_config(cfg)
    return status


def stage_evolve(cfg: dict, store: Store, arms=None, proposers=None, orders=None,
                 require_llm: bool = False) -> None:
    _run_evolve_collection(
        cfg, store, "evolution", cfg["evolution"]["n_stages"],
        arms, proposers, orders, require_llm=require_llm,
    )


def _verify_llm_cache_replay(store: Store, model: str | None) -> bool:
    """Confirm that cached LLM responses can be replayed offline without an API key."""
    from diagfid.evolution.llm import LLMClient

    cache_path = store.path("evolution", "llm_cache.jsonl")
    if not cache_path.exists():
        return False
    lines = [ln for ln in cache_path.read_text().splitlines() if ln.strip()]
    if not lines:
        return False
    import json

    first = json.loads(lines[0])
    req = first.get("request") or {}
    replay = LLMClient(
        model=req.get("model") or model,
        temperature=req.get("temperature", 0.7),
        cache_path=cache_path,
        max_tokens=req.get("max_tokens", 4000),
    )
    replay.api_key = None
    if not replay.available():
        return False
    out = replay.complete(req["messages"], seed=req.get("seed", 0))
    return bool(out == first.get("response") and replay.log and replay.log[-1].get("cached"))


# ------------------------------------------------------------------------------ evolve-pilot
def stage_evolve_pilot(
    cfg: dict,
    store: Store,
    pilot_stages: int | None = None,
    require_llm: bool = False,
    shard_spec: str | None = None,
) -> dict:
    """Public-only LLM preflight and short evolution comparison (never touches hidden cases)."""
    from diagfid.analysis.report import write_evolve_pilot
    from diagfid.experiments.evaluation import evaluate_evolve_pilot

    if require_llm:
        from diagfid.evolution.llm import LLMClient

        llm_cfg = cfg["evolution"].get("llm") or {}
        probe_client = LLMClient(
            model=llm_cfg.get("model"),
            cache_path=store.path("evolution", "llm_cache.jsonl"),
        )
        if not probe_client.available():
            raise RuntimeError(
                "正式实验预检要求配置语言模型（DIAGFID_LLM_MODEL 与 DIAGFID_LLM_API_KEY / "
                "OPENAI_API_KEY），未检测到可用配置。")

    stage_plan(cfg, store)
    pub = ("dev", "promotion")
    stage_warmup(cfg, store, shard_spec, pub)
    stage_menu(cfg, store, shard_spec, pub)
    stage_score(cfg, store, pub)
    stage_features(cfg, store, shard_spec, pub)

    n_stages = min(
        int(pilot_stages if pilot_stages is not None else cfg["evolution"].get("pilot_stages", 3)),
        int(cfg["evolution"]["n_stages"]),
    )
    main_order = cfg["dev_orders"][0]
    status = _run_evolve_collection(
        cfg, store, "evolve_pilot", n_stages,
        arms=["phys"], proposers=cfg["evolution"]["proposers"], orders=[main_order],
        require_llm=require_llm,
    )
    llm_ran = isinstance(status.get(f"phys_llm/{main_order}"), dict)
    replay_ok = _verify_llm_cache_replay(
        store, (cfg["evolution"].get("llm") or {}).get("model")
    ) if llm_ran else None
    result = evaluate_evolve_pilot(
        cfg, store, store.root / "evolve_pilot", n_stages, status, replay_ok
    )
    store.save("evaluation/evolve_pilot.json", result)
    store.write_text("report/evolve_pilot.md", write_evolve_pilot(result, cfg))
    log.info("evolve-pilot (%d stages): preflight_ok=%s", n_stages,
             result["preflight"].get("preflight_ok"))
    return result


# ------------------------------------------------------------------------------------- pilot
def stage_pilot(cfg: dict, store: Store, shard_spec: str | None = None) -> dict:
    """Development-set nodes 1 and 2. Hidden cases and program evolution are not run."""
    from diagfid.experiments.evaluation import run_pilot

    stage_plan(cfg, store)
    dev = ("dev",)
    stage_warmup(cfg, store, shard_spec, dev)
    stage_menu(cfg, store, shard_spec, dev)
    stage_score(cfg, store, dev)
    stage_features(cfg, store, shard_spec, dev)
    return run_pilot(cfg, store)


# -------------------------------------------------------------------------------- calibrate
def stage_calibrate(cfg: dict, store: Store, family: str = "burgers1d", steps: int = 30) -> dict:
    """Measure seconds per CU and the relative cost of a diagnostic residual point."""
    from diagfid.experiments.tasks import sample_params

    params = sample_params(family, np.random.default_rng(0))
    problem = make_problem(family, params)
    tr = Trainer(problem, {**cfg["train"], "weighting": {"scheme": "fixed"}, "schedule": []}, 0)

    def sync():
        # CUDA kernels run asynchronously; timers are only meaningful after a sync
        if str(tr.device).startswith("cuda"):
            torch.cuda.synchronize()

    tr.train(3)
    sync()
    t0 = time.perf_counter()
    tr.train(steps)
    sync()
    sec_per_cu = (time.perf_counter() - t0) / steps
    n = tr.cfg["batch"]["interior"]
    X = problem.sample_interior(n, tr.gen, tr.dtype, tr.device)
    sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        problem.residual_and_value(tr.model, X, create_graph=False)
    sync()
    ratio = (time.perf_counter() - t0) / steps / sec_per_cu
    out = {"family": family, "seconds_per_cu": sec_per_cu, "residual_cost_ratio": ratio,
           "device": str(tr.device), "dtype": str(tr.dtype), "torch": torch.__version__,
           "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    store.save("calibration.json", out)
    return out
