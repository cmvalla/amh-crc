#!/usr/bin/env python3
"""
Generates publication-ready SVG & PNG figures for AMH-CRC v1.1.0 directly from
verified JSON results and cached raw logits:
  1. figures/fig1_risk_coverage_alpha.{svg,png} — Empirical FW Risk vs. target alpha
     (with y = x guarantee line & +/-1 std bands) and Per-Head Coverage across
     ContractNLI-Long (Q=17, K=3) and HelpSteer2 (Q=5, K=5).
  2. figures/fig2_asymmetry_ablation_R.{svg,png} — Coverage, Selective Acc., and
     Doc Critical Leak Rate vs. asymmetry ratio R in {5, 10, 20, 50} at alpha = 0.05.
  3. figures/fig3_miscalibration_scaling.{svg,png} — Scaling with Q in {5, 17, 50, 100}
     (Exp 1 correlated heads + Exp 2 heterogeneous miscalibration stress test).

License: MIT (c) 2026 Carlo Maria Valla
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from amh_crc_core import (
    accept_amh_crc,
    accept_symmetric_fw_crc,
    calibrate_amh_crc,
    calibrate_pac_amh_crc,
    calibrate_symmetric_fw_crc,
    evaluate_acceptance_rule,
    fit_miscalibration_weights,
)

FIG_DIR = Path("figures")
CACHE_DIR = Path("logits_cache")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _sweep_alpha_curves(
    npz_path: Path,
    critical_class: int,
    alphas: np.ndarray,
    n_resplits: int = 100,
    seed: int = 777,
) -> Dict[str, Dict[str, List[float]]]:
    d = np.load(npz_path)
    aux_p, aux_y = softmax_np(d["aux_l"]), d["aux_y"]
    ca_p, ca_y = softmax_np(d["ca_l"]), d["ca_y"]
    te_p, te_y = softmax_np(d["te_l"]), d["te_y"]
    n_cal = ca_y.shape[0]
    pool_p = np.concatenate([ca_p, te_p], axis=0)
    pool_y = np.concatenate([ca_y, te_y], axis=0)
    n_tot, Q, _ = pool_p.shape
    v_u = np.ones(Q, dtype=np.float64)
    v_aux = fit_miscalibration_weights(aux_p, aux_y, critical_class)
    rng = np.random.default_rng(seed)

    keys = ["sym_fw_crc", "amh_uniform", "amh_weighted", "pac_amh"]
    out = {k: {"r_mean": [], "r_std": [], "c_mean": [], "c_std": []} for k in keys}

    for alpha in alphas:
        r_buf = {k: [] for k in keys}
        c_buf = {k: [] for k in keys}
        for _ in range(n_resplits):
            perm = rng.permutation(n_tot)
            ci, ti = perm[:n_cal], perm[n_cal:]
            cp, cy = pool_p[ci], pool_y[ci]
            tp, ty = pool_p[ti], pool_y[ti]

            ls = calibrate_symmetric_fw_crc(cp, cy, float(alpha), critical_class)
            es = evaluate_acceptance_rule(accept_symmetric_fw_crc(tp, ls, critical_class), tp, ty, critical_class)
            r_buf["sym_fw_crc"].append(es["fw_asym_risk"] * 100.0)
            c_buf["sym_fw_crc"].append(es["per_head_coverage"] * 100.0)

            lu = calibrate_amh_crc(cp, cy, float(alpha), v_u, critical_class)
            eu = evaluate_acceptance_rule(accept_amh_crc(tp, v_u, lu, critical_class), tp, ty, critical_class)
            r_buf["amh_uniform"].append(eu["fw_asym_risk"] * 100.0)
            c_buf["amh_uniform"].append(eu["per_head_coverage"] * 100.0)

            lm = calibrate_amh_crc(cp, cy, float(alpha), v_aux, critical_class)
            em = evaluate_acceptance_rule(accept_amh_crc(tp, v_aux, lm, critical_class), tp, ty, critical_class)
            r_buf["amh_weighted"].append(em["fw_asym_risk"] * 100.0)
            c_buf["amh_weighted"].append(em["per_head_coverage"] * 100.0)

            lp = calibrate_pac_amh_crc(cp, cy, float(alpha), 0.05, v_aux, critical_class)
            ep = evaluate_acceptance_rule(accept_amh_crc(tp, v_aux, lp, critical_class), tp, ty, critical_class)
            r_buf["pac_amh"].append(ep["fw_asym_risk"] * 100.0)
            c_buf["pac_amh"].append(ep["per_head_coverage"] * 100.0)

        for k in keys:
            out[k]["r_mean"].append(float(np.mean(r_buf[k])))
            out[k]["r_std"].append(float(np.std(r_buf[k], ddof=1)))
            out[k]["c_mean"].append(float(np.mean(c_buf[k])))
            out[k]["c_std"].append(float(np.std(c_buf[k], ddof=1)))
    return out


def make_fig1() -> None:
    alphas = np.array([0.02, 0.04, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20])
    cnli = _sweep_alpha_curves(CACHE_DIR / "contractnli_long_L1024_seed42.npz", critical_class=2, alphas=alphas, n_resplits=100, seed=777)
    hs2 = _sweep_alpha_curves(CACHE_DIR / "helpsteer2_Q5_K5_seed42.npz", critical_class=0, alphas=alphas, n_resplits=100, seed=888)

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

    styles = [
        ("amh_weighted", "AMH-CRC Miscal-Weighted (Ours)", "#1b6ca8", "-", "o"),
        ("amh_uniform", "AMH-CRC Uniform (Ours)", "#2ca02c", "--", "s"),
        ("pac_amh", "PAC-AMH-CRC (1-δ=0.95)", "#9467bd", "-.", "^"),
        ("sym_fw_crc", "Symmetric FW-CRC (1-change ablation)", "#d62728", ":", "D"),
    ]

    datasets = [
        ("ContractNLI-Long (Q=17, K=3, n_cal=61)", cnli, 0),
        ("HelpSteer2 (Q=5, K=5, n_cal=1,000)", hs2, 1),
    ]

    a_pct = alphas * 100.0
    for title, data, col in datasets:
        ax_r = axes[0, col]
        ax_c = axes[1, col]

        ax_r.plot(a_pct, a_pct, color="black", linestyle="--", linewidth=1.2, label="Target bound (Risk = α)")
        for key, label, color, ls, mk in styles:
            rm = np.array(data[key]["r_mean"])
            rs = np.array(data[key]["r_std"])
            cm = np.array(data[key]["c_mean"])
            cs = np.array(data[key]["c_std"])
            ax_r.plot(a_pct, rm, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=label)
            ax_r.fill_between(a_pct, np.maximum(0, rm - rs), rm + rs, color=color, alpha=0.10)
            ax_c.plot(a_pct, cm, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=label)
            ax_c.fill_between(a_pct, np.maximum(0, cm - cs), np.minimum(100, cm + cs), color=color, alpha=0.10)

        ax_r.set_title(f"{title}\nEmpirical FW Asymmetric Risk vs. α")
        ax_r.set_xlabel("Target Risk Level α (%)")
        ax_r.set_ylabel("Empirical FW Risk (%)")
        ax_r.legend(fontsize=8, loc="upper left")

        ax_c.set_title(f"{title}\nPer-Head Coverage vs. α")
        ax_c.set_xlabel("Target Risk Level α (%)")
        ax_c.set_ylabel("Per-Head Coverage (%)")
        ax_c.set_ylim(-2, 102)
        ax_c.legend(fontsize=8, loc="lower right")

    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig1_risk_coverage_alpha.{ext}", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    exp3 = json.loads(Path("exp3_real_datasets_results.json").read_text())
    exp4 = json.loads(Path("exp4_helpsteer2_results.json").read_text())
    ratios = [5, 10, 20, 50]

    # Average ContractNLI R-ablation across the 3 seeds
    seeds = exp3["contractnli_long_Q17"]["seeds"]
    cnli_cov, cnli_acc, cnli_leak = [], [], []
    for R in ratios:
        rk = f"R_{R}"
        cnli_cov.append(np.mean([exp3["contractnli_long_Q17"]["per_seed"][f"seed_{s}"]["ablation_R_alpha05"][rk]["per_head_cov_mean_pct"] for s in seeds]))
        cnli_acc.append(np.mean([exp3["contractnli_long_Q17"]["per_seed"][f"seed_{s}"]["ablation_R_alpha05"][rk]["selective_acc_mean_pct"] for s in seeds]))
        cnli_leak.append(np.mean([exp3["contractnli_long_Q17"]["per_seed"][f"seed_{s}"]["ablation_R_alpha05"][rk]["doc_crit_leak_mean_pct"] for s in seeds]))

    hs_cov = [exp4["ablation_R_alpha05"][f"R_{R}"]["per_head_cov_mean_pct"] for R in ratios]
    hs_acc = [exp4["ablation_R_alpha05"][f"R_{R}"]["selective_acc_mean_pct"] for R in ratios]
    hs_leak = [exp4["ablation_R_alpha05"][f"R_{R}"]["doc_crit_leak_mean_pct"] for R in ratios]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)
    x = np.arange(len(ratios))
    labels = [f"R={R}\n(w_b={1/R:.2f})" for R in ratios]

    for ax, title, cov, acc, leak in [
        (axes[0], "ContractNLI-Long (Q=17, K=3, α=0.05)", cnli_cov, cnli_acc, cnli_leak),
        (axes[1], "HelpSteer2 (Q=5, K=5, α=0.05)", hs_cov, hs_acc, hs_leak),
    ]:
        ax.plot(x, cov, marker="o", linewidth=2.0, color="#1b6ca8", label="Per-Head Coverage (%)")
        ax.plot(x, acc, marker="s", linewidth=2.0, color="#2ca02c", label="Selective Accuracy (%)")
        ax.plot(x, leak, marker="^", linewidth=2.0, color="#d62728", linestyle="--", label="Doc Critical Leak Rate (%)")
        ax.axvline(1.5, color="gray", linestyle=":", linewidth=1.2)
        ax.text(0.5, 96, "w_benign > α\n(benign constrained)", ha="center", va="top", fontsize=8, color="#444444")
        ax.text(2.5, 96, "w_benign ≤ α\n(critical-dominated)", ha="center", va="top", fontsize=8, color="#444444")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(-2, 104)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(title)
        ax.legend(fontsize=8.5, loc="center right")

    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig2_asymmetry_ablation_R.{ext}", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    exp1 = json.loads(Path("exp1_monte_carlo_results.json").read_text())
    exp2 = json.loads(Path("exp2_miscalibration_results.json").read_text())

    # Panel A: n_cal=61 across Q in {5, 17, 50, 100}
    rows_n61 = [r for r in exp1["rows"] if r["n_cal"] == 61]
    qs = [r["Q"] for r in rows_n61]

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    ax1 = axes[0]
    ax1.plot(qs, [r["amh_crc_weighted"]["per_head_cov_pct"] for r in rows_n61], marker="o", linewidth=2.0, color="#1b6ca8", label="AMH-CRC Weighted (Ours)")
    ax1.plot(qs, [r["symmetric_fw_crc"]["per_head_cov_pct"] for r in rows_n61], marker="D", linewidth=1.8, linestyle="-.", color="#ff7f0e", label="Symmetric FW-CRC")
    ax1.plot(qs, [r["joint_max_score_sym"]["per_head_cov_pct"] for r in rows_n61], marker="s", linewidth=1.8, linestyle="--", color="#2ca02c", label="Joint Max-Score Sym.")
    ax1.plot(qs, [r["bonferroni_exact"]["per_head_cov_pct"] for r in rows_n61], marker="^", linewidth=1.8, linestyle=":", color="#d62728", label="Exact Bonferroni (vacuous Q≥17)")
    ax1.set_title("Exp 1: Coverage Scaling vs. Head Count Q\n(n_cal = 61, α = 10%, ρ = 0.4)")
    ax1.set_xlabel("Number of Correlated Heads Q")
    ax1.set_ylabel("Per-Head Coverage (%)")
    ax1.set_ylim(-4, 100)
    ax1.legend(fontsize=8.2, loc="lower left")

    ax2 = axes[1]
    e2_rows = exp2["rows"]
    labels = [f"Q={r['Q']}\nn={r['n_cal']}" for r in e2_rows]
    x = np.arange(len(e2_rows))
    w = 0.35
    u_cov = [r["amh_uniform"]["per_head_cov_pct"] for r in e2_rows]
    w_cov = [r["amh_miscal_weighted"]["per_head_cov_pct"] for r in e2_rows]
    ax2.bar(x - w / 2, u_cov, width=w, color="#9ecae1", edgecolor="#1b6ca8", label="AMH-CRC Uniform")
    ax2.bar(x + w / 2, w_cov, width=w, color="#1b6ca8", label="AMH-CRC Miscal-Weighted (Ours)")
    for i, (uc, wc) in enumerate(zip(u_cov, w_cov)):
        gain = wc - uc
        if gain > 1.0:
            ax2.text(i + w / 2, wc + 1.8, f"+{gain:.1f} pp", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b6ca8")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("Per-Head Coverage (%)")
    ax2.set_title("Exp 2: Heterogeneous Overconfidence Stress Test\n(30% heads at T_q = 0.30, α = 10%)")
    ax2.legend(fontsize=8.5, loc="upper right")

    for ext in ("svg", "png"):
        fig.savefig(FIG_DIR / f"fig3_miscalibration_scaling.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    print("FIGURES_GENERATED_OK:", sorted(p.name for p in FIG_DIR.iterdir()), flush=True)


if __name__ == "__main__":
    main()
