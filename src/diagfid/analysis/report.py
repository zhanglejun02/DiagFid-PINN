from __future__ import annotations

import json

import numpy as np

from diagfid.analysis import stats
from diagfid.experiments.store import Store


def write_pilot(pilot: dict, cfg: dict) -> str:
    """Development-set node 1 and node 2, without a hidden-set evaluation."""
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
    lines += [f"Budget (CU): warm-up {b['warmup_cu']:.0f}, continuation {b['mechanism_cu']:.0f}, "
              f"total {b['total_cu']:.0f}, diagnostic cap {b['diag_cap_cu']:.0f}.", ""]
    gate = (result.get("pilot") or {}).get("gates") or {}
    target = summary.get("effect_target") or {}
    if gate or target:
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
