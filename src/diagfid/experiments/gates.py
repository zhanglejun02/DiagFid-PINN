"""Pre-registered pilot decisions and the hidden-set effect target.

The factor-of-two target measures solution quality against KEEP and the best fixed action.
Meeting it does not prove that evolving the diagnostic program did the work, and missing it
does not by itself make the result unusable. That claim is the incremental gain against
fixed physics measurements, a strong ranker, and a same-budget numerical search.
"""

from __future__ import annotations

import math

import numpy as np

from diagfid.analysis import stats

# At least this fraction of development cases must beat KEEP by the tie tolerance.
NODE1_MIN_CASE_FRACTION = 0.30
# Pre-registered effect target: deployed error at most half of KEEP and of the best fixed action.
EFFECT_TARGET_LOG10_GAIN = math.log10(2)
EFFECT_TARGET_ALPHA = 0.05
CONTRIBUTION_BASELINES = ("fixed_phys", "raw_ranker_trees", "evolved_phys_search")
HEAD_LABELS = {
    "ridge": "岭回归",
    "trees": "极端随机树",
    "knn": "近邻检索",
    "policy": "决策列表",
}


def feature_gain(regret_new, regret_base, groups, n_boot: int) -> dict:
    """Paired configuration-level difference ``new - base``. Negative means ``new`` is better."""
    effect = stats.paired_effect(regret_new, regret_base, groups, n_boot)
    mean, hi = effect["mean"], effect["ci"][1]
    effect["pass"] = bool(np.isfinite(mean) and mean < 0 and np.isfinite(hi) and hi < 0)
    return effect


def _comparison_sentence(new: str, base: str, effect: dict) -> str:
    mean = effect["mean"]
    word = "低" if mean < 0 else "高"
    end = "通过：收益的 95% 区间整体低于 0。" if effect["pass"] else "未通过。"
    return (f"开发集按配置分组交叉验证，{new}的选择遗憾比{base}{word} {abs(mean):.3f}（log10），"
            f"95% 区间 [{effect['ci'][0]:.3f}, {effect['ci'][1]:.3f}]，"
            f"更低的配置占 {effect['win_rate']:.0%}。{end}")


def node1_gate(pilot: dict, tie_tol: float) -> dict:
    """Is the repair decision distinguishable on the development set?"""
    median = float(pilot["keep_gap_quantiles"][1])
    frac = float(pilot["frac_cases_beating_keep_by_tie_tol"])
    dominant = bool(pilot["dominant_action_warning"])
    ratio = float(10 ** (-median))
    ok = bool(median >= tie_tol and frac >= NODE1_MIN_CASE_FRACTION and not dominant)
    sentence = (f"开发集上，最优动作的误差中位数是 KEEP 的 {ratio:.2f} 倍"
                f"（log10 差 {median:.3f}，门槛是并列容差 {tie_tol:g}）。"
                f"超过并列容差的案例占 {frac:.0%}（门槛 {NODE1_MIN_CASE_FRACTION:.0%}）。")
    sentence += ("有单个动作在超过 70% 的案例上最优。" if dominant
                 else "没有动作在超过 70% 的案例上最优。")
    sentence += "节点一通过：动作收益可以区分。" if ok else "节点一未通过。"
    return {"pass": ok, "median_keep_gap": median, "error_ratio_best_over_keep": ratio,
            "min_median_gap": tie_tol, "min_case_fraction": NODE1_MIN_CASE_FRACTION,
            "sentence": sentence}


def _unavailable(reason: str) -> dict:
    return {"pass": False, "available": False, "reason": reason, "sentence": reason}


def node2_gate(info: dict) -> dict:
    """Does a coarse error summary help, and do fixed physics measurements beat plain logs?"""
    caveat = info.get("caveat", "")
    representation = info.get("representation")
    primary_head = info.get("primary_head") or "ridge"
    head_label = HEAD_LABELS.get(primary_head, primary_head)
    h0_all = info.get("h0_oracle_vs_logs") or {}
    h0 = h0_all.get(primary_head) or h0_all.get("ridge")
    h0_ridge = h0_all.get("ridge")
    trees = h0_all.get("trees")
    phys = info.get("physics_vs_logs")
    phys_ridge = info.get("physics_vs_logs_ridge")
    raw = info.get("physics_vs_raw")
    if h0 is None:
        h0_block = _unavailable(info.get("reason") or "误差上限检验没有跑")
    else:
        used_label = HEAD_LABELS.get(primary_head if primary_head in h0_all else "ridge",
                                     primary_head)
        sentence = _comparison_sentence(f"粗误差摘要（{representation}，{used_label}）",
                                        "标准日志", h0)
        if trees is not None and h0_ridge is not None and bool(trees["pass"]) != bool(
                h0_ridge["pass"]):
            sentence += "树模型的结论和岭回归不一致，所以这项结果依赖预测头。"
        sentence += ("这项通过只说明这种粗摘要加上预测头已经能降低选择遗憾。" if h0["pass"]
                     else caveat)
        h0_block = {**h0, "sentence": sentence}
    if phys is None:
        phys_block = _unavailable(info.get("reason") or "固定物理测量还不能和标准日志比较")
    else:
        label_prefix = ("固定物理测量" if primary_head == "ridge"
                        else f"固定物理测量（主头：{head_label}）")
        sentence = _comparison_sentence(label_prefix, "标准日志", phys)
        if primary_head != "ridge" and phys_ridge is not None:
            r_word = "低" if phys_ridge["mean"] < 0 else "高"
            r_end = "通过" if phys_ridge["pass"] else "未通过"
            sentence += (f"（预注册岭回归对照保留：比标准日志{r_word} "
                         f"{abs(phys_ridge['mean']):.3f}，95% 区间 "
                         f"[{phys_ridge['ci'][0]:.3f}, {phys_ridge['ci'][1]:.3f}]，{r_end}。）")
        phys_block = {**phys, "head": primary_head, "sentence": sentence}
    ridge_retained = None
    if phys_ridge is not None:
        ridge_retained = {
            **phys_ridge,
            "head": "ridge",
            "sentence": _comparison_sentence("固定物理测量（岭回归）", "标准日志", phys_ridge),
        }
    raw_block = None
    if raw is not None:
        label_prefix = ("固定物理测量" if primary_head == "ridge"
                        else f"固定物理测量（主头：{head_label}）")
        raw_block = {**raw, "head": primary_head,
                     "sentence": _comparison_sentence(label_prefix, "原始场排序器", raw)}
    return {
        "primary_head": primary_head,
        "h0": h0_block,
        "physics_vs_logs": phys_block,
        "physics_vs_logs_ridge": ridge_retained,
        "physics_vs_raw": raw_block,
        "caveat": caveat,
        "representation": representation,
    }


def effect_target(primary: dict, main: str) -> dict:
    """Hidden-set solution-quality target against KEEP and the best fixed action.

    This is not a verdict on whether evolving the measurement program was worth doing.
    """
    checks = {}
    for name in ("keep", "best_fixed_global"):
        effect = primary.get(name)
        if not effect:
            checks[name] = {"met": False, "reason": "缺少这项比较"}
            continue
        mean, hi, p = effect["mean"], effect["ci"][1], effect["p_holm"]
        ratio = float(10 ** mean)
        magnitude = bool(np.isfinite(mean) and mean <= -EFFECT_TARGET_LOG10_GAIN + 1e-12)
        significant = bool(np.isfinite(hi) and hi < 0 and np.isfinite(p)
                           and p <= EFFECT_TARGET_ALPHA)
        checks[name] = {
            "met": bool(magnitude and significant),
            "log10_difference": mean,
            "error_ratio": ratio,
            "ci": effect["ci"],
            "p_holm": p,
            "magnitude": magnitude,
            "significant": significant,
        }
    met = all(checks[name]["met"] for name in ("keep", "best_fixed_global"))
    bits = []
    for name, label in (("keep", "KEEP"), ("best_fixed_global", "开发集最强固定动作")):
        item = checks[name]
        if "error_ratio" not in item:
            bits.append(f"相对{label}的比较缺失")
            continue
        bits.append(f"相对{label}的误差比是 {item['error_ratio']:.2f}（主方法 / 对照），"
                    f"Holm p={item['p_holm']:.3f}")
    head = "预注册效果目标达到。" if met else "预注册效果目标未达到。"
    rule = ("预注册效果目标只衡量相对 KEEP 和开发集最强固定动作的求解收益："
            "部署误差的几何平均不超过对照的一半，95% 区间整体为负，"
            "并且 Holm 校正后的 p 不超过 0.05。"
            "达到两倍不证明诊断程序进化有效，没达到两倍也不否定论文价值。"
            "要说明进化有效，还得在相同历史、预测头和预算下，"
            "看到相对固定物理测量、强排序器和同预算数值搜索的增量。")
    return {"met": met, "main_method": main, "alpha": EFFECT_TARGET_ALPHA,
            "max_error_ratio": 0.5, "comparisons": checks, "rule": rule,
            "contribution_baselines": list(CONTRIBUTION_BASELINES),
            "sentence": f"隐藏集上，{main} 的部署误差：" + "；".join(bits) + "。" + head}


def _claim_pass(effect: dict | None) -> bool:
    if not effect:
        return False
    mean, ci = effect.get("mean"), effect.get("ci") or [float("nan"), float("nan")]
    return bool(np.isfinite(mean) and mean < 0 and np.isfinite(ci[1]) and ci[1] < 0)


def contribution_claims(
    methods: dict,
    comparisons: dict,
    main: str,
    search_vs_fixed: dict | None = None,
) -> dict:
    """Separate 'learning what to measure vs fixed observations' from 'LLM vs numerical search'."""
    vs_fixed = (comparisons.get("fixed_phys") or {}).get("deploy_log_err")
    vs_fixed_regret = (comparisons.get("fixed_phys") or {}).get("regret")
    vs_raw = (comparisons.get("raw_ranker_trees") or {}).get("deploy_log_err")
    vs_search = (comparisons.get("evolved_phys_search") or {}).get("deploy_log_err")
    vs_search_regret = (comparisons.get("evolved_phys_search") or {}).get("regret")

    learn_ok = _claim_pass(vs_fixed)
    raw_ok = _claim_pass(vs_raw)
    llm_available = main == "diagfid" and "evolved_phys_search" in methods
    llm_ok = _claim_pass(vs_search) if llm_available else False

    parts = []
    if vs_fixed is not None:
        parts.append(
            f"主张 A（学习测量优于固定物理测量）：{main} 相对 fixed_phys 的部署对数误差差为 "
            f"{vs_fixed['mean']:.4f}，95% 区间 [{vs_fixed['ci'][0]:.4f}, {vs_fixed['ci'][1]:.4f}]"
            + ("（支持）。" if learn_ok else "（未达区间整体为负）。")
        )
    if llm_available and vs_search is not None:
        parts.append(
            f"主张 B（语言模型提议器优于同预算数值搜索）：diagfid 相对 evolved_phys_search 的部署"
            f"对数误差差为 {vs_search['mean']:.4f}，95% 区间 "
            f"[{vs_search['ci'][0]:.4f}, {vs_search['ci'][1]:.4f}]"
            + ("（支持语言模型提议器的额外价值）。"
               if llm_ok else "（未达区间整体为负；若主张 A 成立，这不否定测量学习本身，"
               "只说明提议器相对同预算数值搜索无显著增量）。")
        )
    elif not llm_available:
        parts.append("主张 B（语言模型提议器对比同预算数值搜索）：未运行 LLM 提议器臂（diagfid），"
                     "无法评估语言模型相对数值搜索的增量。")
    return {
        "main_method": main,
        "learning_vs_fixed": {
            "pass": learn_ok,
            "also_beats_raw_trees": raw_ok,
            "deploy_log_err": vs_fixed,
            "regret": vs_fixed_regret,
            "vs_raw_ranker_trees": vs_raw,
            "search_vs_fixed_phys": search_vs_fixed,
        },
        "llm_vs_search": {
            "available": llm_available,
            "pass": llm_ok,
            "deploy_log_err": vs_search,
            "regret": vs_search_regret,
        },
        "sentence": " ".join(parts),
    }
