from __future__ import annotations

import json

import numpy as np

from diagfid.analysis import stats
from diagfid.experiments.store import Store

REP_LABELS = {
    "logs": "标准日志 (`logs`)",
    "raw": "原始场特征 (`raw`)",
    "fixed_phys": "固定物理测量 (`fixed_phys`)",
}


def _render_feature_head_table(info: dict) -> list[str]:
    matrix = (info or {}).get("feature_head_matrix")
    if not matrix:
        return []
    primary = info.get("primary_head") or "ridge"
    lines = [
        f"## 开发集特征 × 预测头比较（分组交叉验证，当前主头：`{primary}`，不含隐藏集与留出族）",
        "",
        "| 特征表示 | 诊断成本 (CU) | Ridge 遗憾 [95% CI] | Ridge 部署 log10 误差 | "
        "Trees 遗憾 [95% CI] | Trees 部署 log10 误差 | KNN 遗憾 [95% CI] | KNN 部署 log10 误差 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for rep in ("logs", "raw", "fixed_phys"):
        row = matrix.get(rep) or {}
        if not row:
            continue
        diag_cu = _f((row.get("ridge") or {}).get("diag_cu"), 2)
        cols = [REP_LABELS.get(rep, rep), diag_cu]
        for h in ("ridge", "trees", "knn"):
            cell = row.get(h) or {}
            cols.append(f"{_f(cell.get('regret'))} {_ci(cell.get('regret_ci'))}")
            cols.append(_f(cell.get("deploy_log_err")))
        lines.append("| " + " | ".join(cols) + " |")
    lines.append("")
    return lines


def _render_baseline_audit(audit: dict | None) -> list[str]:
    if not audit or not audit.get("by_family"):
        return []
    lines = [
        "## 开发集基础管线与参考解核查（按方程族）",
        "",
        "| 方程族 | 配置数 | 预热误差几何平均 | KEEP 最终误差几何平均 | "
        "最优动作误差几何平均 | 参考解最差相对误差 |",
        "|---|---|---|---|---|---|",
    ]
    for fam, s in audit["by_family"].items():
        ref_str = f"{s['max_ref_accuracy']:.2e}" if s.get("max_ref_accuracy") else "analytic"
        lines.append(
            f"| {fam} | {s['n_configs']} | {s['geomean_warmup_rel_l2']:.3e} | "
            f"{s['geomean_keep_rel_l2']:.3e} | {s['geomean_best_rel_l2']:.3e} | {ref_str} |"
        )
    if audit.get("reference_floor_warnings"):
        lines.append("")
        lines.append("- **警告**：以下配置的最小 PINN 误差已接近参考解精度的 10 倍以内："
                     + ", ".join(audit["reference_floor_warnings"]))
    lines.append("")
    return lines


def write_pilot(pilot: dict, cfg: dict) -> str:
    """Development-set node 1, node 2 and Feature x Head matrix, without hidden cases."""
    lines = [f"# 开发集先导: {cfg['experiment']}", ""]
    gate = pilot.get("gates") or {}
    if gate.get("node1"):
        lines.append(gate["node1"]["sentence"])
        lines.append("")
    node2 = gate.get("node2") or {}
    for key in ("h0", "physics_vs_logs", "physics_vs_raw"):
        block = node2.get(key) or {}
        if block.get("sentence"):
            lines.append(block["sentence"])
            lines.append("")
    if gate.get("continue_sentence"):
        lines.append(gate["continue_sentence"])
        lines.append("")
    if pilot.get("label_noise_sd") is not None:
        qs = pilot.get("label_noise_quantiles") or [None, None]
        lines.append(
            f"重复续训标签噪声 SD：RMS={_f(pilot['label_noise_sd'], 4)}，"
            f"中位数={_f(qs[0], 4)}，90% 分位={_f(qs[1], 4)} "
            f"（共 {pilot.get('n_replicated_runs', 0)} 组）。"
        )
        lines.append("")
    lines.extend(_render_feature_head_table(pilot.get("information") or {}))
    lines.extend(_render_baseline_audit(pilot.get("baseline_audit")))
    return "\n".join(lines) + "\n"


def write_evolve_pilot(ep: dict, cfg: dict) -> str:
    """Public-data LLM preflight and short evolution comparison report."""
    lines = [
        f"# 公开集进化预检与短进化先导: {cfg['experiment']}",
        "",
        f"阶段数: {ep['n_stages']}（公开开发配置 {ep['n_dev_configs']} 个，"
        f"晋级留出配置 {ep['n_promotion_configs']} 个），统一预测头: `{ep['head']}`。"
        "隐藏配置与留出族未读取。",
        "",
        "## 1. 语言模型提议器预检",
        "",
    ]
    pf = ep.get("preflight") or {}
    if pf.get("llm_available"):
        lines += [
            f"- 模型标识: `{pf.get('llm_model')}`，提示词指纹: `{pf.get('prompt_sha256')}`",
            f"- 调用统计: 共 {pf.get('llm_calls')} 次（新请求 {pf.get('llm_uncached')} 次，"
            f"prompt tokens={pf.get('llm_prompt_tokens')}，"
            f"completion tokens={pf.get('llm_completion_tokens')}）",
            f"- 候选解析与去重: 有效候选 {pf.get('total_valid_candidates')} 个，"
            f"去重后独立程序 {pf.get('unique_candidate_signatures')} 个"
            f"（相对初始固定库发生结构修改的独立程序 {pf.get('unique_modified_signatures')} 个），"
            f"被拒候选 {pf.get('rejected_count')} 个",
            f"- 静态成本上限检查: 最大候选成本 {_f(pf.get('max_static_cost_cu'), 3)} CU "
            f"≤ 上限 {_f(pf.get('diag_cap_cu'), 3)} CU -> "
            f"{'通过' if pf.get('cost_cap_respected') else '未通过'}",
            f"- 离线缓存回放核验: {'通过' if pf.get('cache_replay_ok') else '未通过'}",
            f"- 程序演化状态: 候选中出现修改={pf.get('program_changed_in_candidates')}，"
            f"晋级替换当前程序={pf.get('program_promoted')}",
            f"- 预检结论: **{'通过' if pf.get('preflight_ok') else '未通过'}**",
        ]
    else:
        lines.append(f"- 未启用或不可用: {pf.get('reason', 'unknown')}")
    lines.append("")

    for section_title, block_key in (
        ("## 2. 晋级集合（独立公开留出）对比", "promotion_holdout"),
        ("## 3. 公开集合分组交叉验证对比", "public_grouped_cv"),
    ):
        block = ep.get(block_key) or {}
        if not block:
            continue
        lines += [
            section_title,
            "",
            "| 方法 | 配置数 | 诊断成本 (CU) | 选择遗憾 | 95% CI | "
            "计入诊断后部署 log10 误差 | 95% CI |",
            "|---|---|---|---|---|---|---|",
        ]
        for m in ("fixed_phys", "evolved_phys_search", "diagfid"):
            if m not in block:
                continue
            s = block[m]
            lines.append(
                f"| {m} | {s['n_configs']} | {_f(s['diag_cu'], 2)} | {_f(s['regret'])} | "
                f"{_ci(s['regret_ci'])} | {_f(s['deploy_log_err'])} | "
                f"{_ci(s['deploy_log_err_ci'])} |"
            )
        lines.append("")

    claims = ep.get("claims") or {}
    lines += ["## 4. 两项核心比较（配对差，负值表示前者更优）", ""]
    lvf = claims.get("learning_vs_fixed") or {}
    for label_txt, item in (
        ("主张 A1：`diagfid` vs `fixed_phys`（LLM 学习测量相对固定测量）",
         lvf.get("diagfid_vs_fixed_phys")),
        ("主张 A2：`evolved_phys_search` vs `fixed_phys`（数值搜索测量相对固定测量）",
         lvf.get("search_vs_fixed_phys")),
        ("主张 B：`diagfid` vs `evolved_phys_search`（LLM 提议器相对同预算数值搜索）",
         claims.get("llm_vs_search")),
    ):
        if not item:
            lines.append(f"- {label_txt}: 未生成（对应臂未运行）")
            continue
        r, d = item["regret"], item["deploy_log_err"]
        lines.append(
            f"- {label_txt}: 遗憾差 {_f(r['mean'])} {_ci(r['ci'])} (p={_f(r['p'])})；"
            f"部署对数误差差 {_f(d['mean'])} {_ci(d['ci'])} (p={_f(d['p'])})"
        )
    if claims.get("note"):
        lines += ["", f"> {claims['note']}"]
    diffs = ep.get("program_diffs") or {}
    if diffs:
        lines += ["", "## 5. 程序结构变化摘要", ""]
        for k, d in diffs.items():
            lines.append(f"- `{k}`: `{json.dumps(d, ensure_ascii=False)}`")
    lines.append("")
    return "\n".join(lines) + "\n"


def _f(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}"


def _ci(ci, nd=3):
    return f"[{_f(ci[0], nd)}, {_f(ci[1], nd)}]" if ci else "–"


def write_report(store: Store, result: dict, summary: dict, cfg: dict) -> str:
    lines = [f"# DiagFid-PINN report: {cfg['experiment']}", ""]
    b = result["budget"]
    phead = summary.get("primary_head") or result.get("primary_head") or "ridge"
    lines += [f"Budget (CU): warm-up {b['warmup_cu']:.0f}, continuation {b['mechanism_cu']:.0f}, "
              f"total {b['total_cu']:.0f}, diagnostic cap {b['diag_cap_cu']:.0f}. "
              f"Primary head: `{phead}`.", ""]
    gate = (result.get("pilot") or {}).get("gates") or {}
    target = summary.get("effect_target") or {}
    claims = summary.get("contribution_claims") or {}
    if gate or target or claims:
        lines += ["## 先导与效果目标", ""]
        if gate.get("node1"):
            lines.append(f"- {gate['node1']['sentence']}")
        node2 = gate.get("node2") or {}
        if node2.get("h0"):
            lines.append(f"- {node2['h0']['sentence']}")
        if node2.get("physics_vs_logs"):
            lines.append(f"- {node2['physics_vs_logs']['sentence']}")
        if node2.get("physics_vs_raw"):
            lines.append(f"- {node2['physics_vs_raw']['sentence']}")
        if gate.get("continue_sentence"):
            lines.append(f"- {gate['continue_sentence']}")
        if target.get("sentence"):
            lines.append(f"- 规则：{target['rule']}")
            lines.append(f"- {target['sentence']}")
            lines.append("- 方法贡献看次要比较里相对固定物理测量、强排序器和同预算数值搜索的增量，"
                         "不由上面的效果目标代替。")
        if claims.get("sentence"):
            lines.append(f"- {claims['sentence']}")
        lines.append("")
    p = result.get("pilot", {})
    if p:
        lines += ["## Pilot checks (development set)", "",
                  f"- KEEP gap to best action, mean (log10): {_f(p['keep_gap_mean'])}; "
                  f"quantiles 25/50/75/90%: {', '.join(_f(q) for q in p['keep_gap_quantiles'])}",
                  f"- Fraction of cases where some action beats KEEP by more than the tie "
                  f"tolerance: {_f(p['frac_cases_beating_keep_by_tie_tol'])}",
                  f"- Best-action counts: {p['best_action_counts']}",
                  f"- Best fixed action: {p['best_fixed_action']} (regret "
                  f"{_f(p['best_fixed_regret'])})",
                  f"- Label noise SD from continuation replicates: {_f(p['label_noise_sd'])} "
                  f"({p['n_replicated_runs']} replicated runs)",
                  f"- Variance components of best-fixed regret: "
                  f"{json.dumps(p['variance_components_best_fixed_regret'])}",
                  f"- Projected 95% CI half-width by design (configs x seeds): "
                  f"{json.dumps({k: round(v, 3) for k, v in p['ci_halfwidth_by_design'].items()})}"]
        if p.get("dominant_action_warning"):
            lines.append("- **Warning:** one action is best in more than 70% of development "
                         "cases. Consider merging it into the base pipeline (decision node 1).")
        lines.append("")
        lines.extend(_render_feature_head_table(p.get("information") or {}))
        lines.extend(_render_baseline_audit(p.get("baseline_audit")))
    lines += ["## Methods on hidden configurations", "",
              "| method | deployable | configs | regret | 95% CI | in-family | held-out | "
              "deploy log10 err | success | RMST (CU) | diag % |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(summary["methods"].items(), key=lambda kv: (not kv[1]["deployable"],
                                                              kv[1]["subset"] is not None,
                                                              kv[1]["regret"]))
    for m, s in order:
        lines.append(
            f"| {m} | {'yes' if s['deployable'] else 'no'} | {s['n_configs']} | "
            f"{_f(s['regret'])} | {_ci(s['regret_ci'])} | {_f(s.get('regret_in_family'))} | "
            f"{_f(s.get('regret_held_out'))} | {_f(s['deploy_log_err'])} | "
            f"{_f(s['success_rate'], 2)} | {_f(s['rmst_cu'], 0)} | {_f(100 * s['diag_frac'], 2)} |")
    primary = summary.get("primary_endpoint") or {}
    if primary:
        lines += ["", f"## Primary endpoint: `{summary['main_method']}`, all hidden "
                  "configurations", "",
                  "Paired difference in deployed log10 error at equal total CU (negative = main "
                  "method better). Seeds averaged within configurations; configuration-level "
                  "bootstrap CI; sign-flip p-values, Holm-adjusted within this pair.", "",
                  "| baseline | mean difference | 95% CI | p | p (Holm) | configs |",
                  "|---|---|---|---|---|---|"]
        for k, d in primary.items():
            lines.append(f"| {k} | {_f(d['mean'])} | {_ci(d['ci'])} | {_f(d['p'])} | "
                         f"{_f(d['p_holm'])} | {d['n_configs']} |")
    lines += ["", f"## Secondary: paired comparisons against `{summary['main_method']}`", "",
              "Negative = main method better. Configuration-level bootstrap CI; sign-flip "
              "p-values with Holm correction over this family of comparisons.", "",
              "| baseline | d deploy log10 err | 95% CI | p | p (Holm) | d regret | 95% CI |",
              "|---|---|---|---|---|---|---|"]
    for k, v in summary["comparisons_vs_main"].items():
        d, r = v["deploy_log_err"], v["regret"]
        if not d:
            continue
        lines.append(f"| {k} | {_f(d['mean'])} | {_ci(d['ci'])} | {_f(d['p'])} | "
                     f"{_f(d.get('p_holm'))} | {_f(r['mean'])} | {_ci(r['ci'])} |")
    for key in ("regret", "deploy_log_err"):
        inter = summary.get(f"interaction_2x2_{key}")
        if inter:
            lines += ["", f"## 2x2 ablation ({key}); cells {summary['interaction_cells']}", "",
                      "| effect | mean | 95% CI | p |", "|---|---|---|---|"]
            for name, e in inter.items():
                lines.append(f"| {name} | {_f(e['mean'])} | {_ci(e['ci'])} | {_f(e['p'])} |")
    ft = result.get("forward_transfer", {})
    for tag, curve in ft.items():
        lines += ["", f"## Forward transfer and retention: {tag}", "",
                  "| stage | dev configs | hidden regret | by family |", "|---|---|---|---|"]
        for c in curve:
            fam = ", ".join(f"{k}: {_f(v)}" for k, v in c["by_family"].items())
            lines.append(f"| {c['stage']} | {c['n_dev_configs']} | {_f(c['regret'])} | {fam} |")
    if result.get("path_sensitivity"):
        lines += ["", "## Development-order sensitivity (final programs)", ""]
        lines += [f"- {k}: hidden regret {_f(v)}" for k, v in result["path_sensitivity"].items()]
    if result.get("evolved_programs"):
        lines += ["", "## Evolved programs", ""]
        for k, prog in result["evolved_programs"].items():
            lines += [f"### {k}", "", "```json", json.dumps(prog, indent=1), "```", ""]
    text = "\n".join(lines) + "\n"
    store.write_text("report/report.md", text)
    _plots(store, result, summary)
    return text


def _plots(store: Store, result: dict, summary: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ms = [m for m, s in sorted(summary["methods"].items(), key=lambda kv: kv[1]["regret"])
          if s["subset"] is None]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(ms) + 1))
    vals = [summary["methods"][m]["regret"] for m in ms]
    lo = [summary["methods"][m]["regret"] - summary["methods"][m]["regret_ci"][0] for m in ms]
    hi = [summary["methods"][m]["regret_ci"][1] - summary["methods"][m]["regret"] for m in ms]
    ax.barh(ms, vals, xerr=[lo, hi], color="tab:blue", alpha=0.8)
    ax.set_xlabel("mean repair regret (log10 error), hidden configurations")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(store.path("report", "regret.png"), dpi=150)
    plt.close(fig)
    rows = result["rows"]
    total = result["budget"]["total_cu"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in [summary["main_method"], "keep", "best_fixed_global", "fixed_phys", "logs_head",
              "trial_select"]:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        t, s = stats.kaplan_meier([r["ttt_cu"] for r in rs], [r["reached"] for r in rs])
        ax.step(np.concatenate([[0], t, [total]]), np.concatenate([[1], s, [s[-1] if len(s)
                                                                          else 1]]),
                where="post", label=m)
    ax.set_xlabel("total CU")
    ax.set_ylabel("fraction not yet at threshold")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(store.path("report", "time_to_threshold.png"), dpi=150)
    plt.close(fig)
