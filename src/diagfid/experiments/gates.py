"""Pre-registered go / no-go rules for the pilot and for writing the paper.

The numbers below are the acceptance bar, not a fitted result. A hidden-set improvement that
is statistically detectable but smaller than a factor of two does not clear the paper rule.
"""

from __future__ import annotations

import math

import numpy as np

from diagfid.analysis import stats

# At least this fraction of development cases must beat KEEP by the tie tolerance.
NODE1_MIN_CASE_FRACTION = 0.30
# Deployed error must be at most half the baseline (log10 difference <= -log10(2)).
PAPER_MIN_LOG10_GAIN = math.log10(2)
PAPER_ALPHA = 0.05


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
    h0 = (info.get("h0_oracle_vs_logs") or {}).get("ridge")
    trees = (info.get("h0_oracle_vs_logs") or {}).get("trees")
    phys = info.get("physics_vs_logs")
    raw = info.get("physics_vs_raw")
    if h0 is None:
        h0_block = _unavailable(info.get("reason") or "误差上限检验没有跑")
    else:
        sentence = _comparison_sentence(f"粗误差摘要（{representation}，岭回归）", "标准日志", h0)
        if trees is not None and bool(trees["pass"]) != bool(h0["pass"]):
            sentence += "树模型的结论和岭回归不一致，所以这项结果依赖预测头。"
        sentence += ("这项通过只说明这种粗摘要加上岭回归已经能降低选择遗憾。" if h0["pass"]
                     else caveat)
        h0_block = {**h0, "sentence": sentence}
    if phys is None:
        phys_block = _unavailable(info.get("reason") or "固定物理测量还不能和标准日志比较")
    else:
        phys_block = {**phys, "sentence": _comparison_sentence("固定物理测量", "标准日志", phys)}
    raw_block = None
    if raw is not None:
        raw_block = {**raw, "sentence": _comparison_sentence("固定物理测量", "原始场排序器", raw)}
    return {"h0": h0_block, "physics_vs_logs": phys_block, "physics_vs_raw": raw_block,
            "caveat": caveat, "representation": representation}


def paper_gate(primary: dict, main: str) -> dict:
    """Hidden-set rule for treating the primary endpoint as a paper result."""
    checks = {}
    for name in ("keep", "best_fixed_global"):
        effect = primary.get(name)
        if not effect:
            checks[name] = {"pass": False, "reason": "缺少这项比较"}
            continue
        mean, hi, p = effect["mean"], effect["ci"][1], effect["p_holm"]
        ratio = float(10 ** mean)
        magnitude = bool(np.isfinite(mean) and mean <= -PAPER_MIN_LOG10_GAIN + 1e-12)
        significant = bool(np.isfinite(hi) and hi < 0 and np.isfinite(p) and p <= PAPER_ALPHA)
        checks[name] = {
            "pass": bool(magnitude and significant),
            "log10_difference": mean,
            "error_ratio": ratio,
            "ci": effect["ci"],
            "p_holm": p,
            "magnitude": magnitude,
            "significant": significant,
        }
    ready = all(checks[name]["pass"] for name in ("keep", "best_fixed_global"))
    bits = []
    for name, label in (("keep", "KEEP"), ("best_fixed_global", "开发集最强固定动作")):
        item = checks[name]
        if "error_ratio" not in item:
            bits.append(f"相对{label}的比较缺失")
            continue
        bits.append(f"相对{label}的误差比是 {item['error_ratio']:.2f}（主方法 / 对照），"
                    f"Holm p={item['p_holm']:.3f}")
    head = "可以按预注册主终点写论文。" if ready else "还不能按预注册主终点写论文。"
    rule = ("隐藏集上，主方法相对 KEEP 和开发集最强固定动作的部署误差几何平均都不超过对照的一半，"
            "两项差异的 95% 区间整体为负，并且 Holm 校正后的 p 都不超过 0.05。")
    return {"paper_ready": ready, "main_method": main, "alpha": PAPER_ALPHA,
            "max_error_ratio": 0.5, "comparisons": checks, "rule": rule,
            "sentence": f"隐藏集上，{main} 的部署误差：" + "；".join(bits) + "。" + head}
