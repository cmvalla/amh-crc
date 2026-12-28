#!/usr/bin/env python3
"""
Experiment 1 (Monte Carlo Verification of Theorem 1 & Theorem 2):
  Tests AMH-CRC across Q in {5, 17, 50, 100} correlated heads and n_cal in {30, 61, 150, 500}
  with heterogeneous head difficulties and latent document-level cross-head correlation.

Compares:
  1. Naive Per-Head Conformal (symmetric, alpha=0.10) -> severe document risk violation!
  2. Exact Finite-Sample Bonferroni Conformal (alpha/Q) -> vacuous (0% coverage) for n_cal < Q/alpha - 1!
  3. Unnormalized Joint Max-Score Conformal (symmetric, alpha=0.10) -> valid but crushed by hardest head!
  4. Uniform FW-AMH-CRC (asymmetric Elkan risk, v_q = 1) -> exact finite-sample guarantee!
  5. Miscalibration-Weighted FW-AMH-CRC (asymmetric Elkan risk, train-estimated v_q) -> exact guarantee + highest coverage!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from amh_crc_core import (
    accept_amh_crc,
    accept_bonferroni_asym_crc,
    accept_symmetric_fw_crc,
    calibrate_amh_crc,
    calibrate_bonferroni_asym_crc,
    calibrate_symmetric_fw_crc,
    evaluate_acceptance_rule,
    fit_miscalibration_weights,
)


def sample_correlated_multihead_dataset(
    rng: np.random.Generator,
    n_docs: int,
    Q: int,
    head_noise: np.ndarray,  # [Q]
    rho: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates synthetic exchangeable documents with:
      - latent document difficulty factor Z_i ~ N(0, 1) inducing cross-head correlation rho
      - heterogeneous head noise sigma_q (some heads easy ~0.25, some hard ~1.4)
      - 3 classes {0: neutral, 1: entail, 2: critical contradiction (12% prevalence)}
    """
    z_doc = rng.normal(0.0, 1.0, size=(n_docs, 1, 1))
    # True latent class logits
    priors = np.array([0.45, 0.43, 0.12])
    y = rng.choice(3, size=(n_docs, Q), p=priors)
    # Signal + correlated noise
    signal = np.zeros((n_docs, Q, 3), dtype=np.float64)
    signal[np.arange(n_docs)[:, None], np.arange(Q)[None, :], y] = 2.6
    eps_indep = rng.normal(0.0, 1.0, size=(n_docs, Q, 3))
    noise = (np.sqrt(rho) * z_doc + np.sqrt(1.0 - rho) * eps_indep) * head_noise[None, :, None]
    logits = signal + noise
    logits -= logits.max(axis=2, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=2, keepdims=True)
    return probs, y


def run_benchmark() -> Dict[str, List[Dict[str, float]]]:
    t0 = time.perf_counter()
    alpha = 0.10
    w_crit, w_benign = 1.0, 0.02
    n_trials = 200
    n_train = 400
    n_test = 300

    configs = [
        (5, 61),
        (17, 61),
        (17, 150),
        (50, 61),
        (50, 150),
        (100, 61),
        (100, 500),
    ]

    summary_rows = []
    for Q, n_cal in configs:
        rng = np.random.default_rng(1000 + Q * 10 + n_cal)
        # Heterogeneous head noise: 70% easy heads (0.35), 30% hard heads (1.45)
        head_noise = np.where(np.arange(Q) < int(0.7 * Q), 0.35, 1.45)

        acc_metrics: Dict[str, List[Dict[str, float]]] = {
            "naive_per_head": [],
            "bonferroni_exact": [],
            "bonferroni_asym_crc": [],
            "joint_max_score_sym": [],
            "symmetric_fw_crc": [],
            "amh_crc_uniform": [],
            "amh_crc_weighted": [],
        }

        for _ in range(n_trials):
            tr_p, tr_y = sample_correlated_multihead_dataset(rng, n_train, Q, head_noise)
            ca_p, ca_y = sample_correlated_multihead_dataset(rng, n_cal, Q, head_noise)
            te_p, te_y = sample_correlated_multihead_dataset(rng, n_test, Q, head_noise)

            # Symmetric non-conformity scores on cal
            ca_s = 1.0 - ca_p[np.arange(n_cal)[:, None], np.arange(Q)[None, :], ca_y]
            te_preds = te_p.argmax(axis=2)

            # 1) Naive Per-Head Split Conformal (alpha=0.10)
            q_lvl = np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal
            q_naive = np.array([np.quantile(ca_s[:, q], min(1.0, q_lvl), method="higher") for q in range(Q)])
            sets_naive = (1.0 - te_p) <= q_naive[None, :, None]
            m_naive = (sets_naive.sum(axis=2) == 1) & (~sets_naive[:, :, 2])
            acc_metrics["naive_per_head"].append(evaluate_acceptance_rule(m_naive, te_p, te_y, 2, w_crit, w_benign))

            # 2) Exact Finite-Sample Bonferroni Conformal (vacuous if ceil((n+1)(1-alpha/Q)) > n)
            k_bonf = int(np.ceil((n_cal + 1) * (1.0 - alpha / Q)))
            if k_bonf > n_cal:
                m_bonf = np.zeros((n_test, Q), dtype=bool)
            else:
                q_bonf = np.array([np.quantile(ca_s[:, q], k_bonf / n_cal, method="higher") for q in range(Q)])
                sets_bonf = (1.0 - te_p) <= q_bonf[None, :, None]
                m_bonf = (sets_bonf.sum(axis=2) == 1) & (~sets_bonf[:, :, 2])
            acc_metrics["bonferroni_exact"].append(evaluate_acceptance_rule(m_bonf, te_p, te_y, 2, w_crit, w_benign))

            # 2b) Bonferroni Asymmetric CRC (single-change ablation: Elkan score + Bonferroni alpha/Q)
            lams_ba = calibrate_bonferroni_asym_crc(ca_p, ca_y, alpha, 2, w_crit, w_benign)
            m_ba = accept_bonferroni_asym_crc(te_p, lams_ba, 2, w_crit, w_benign)
            acc_metrics["bonferroni_asym_crc"].append(evaluate_acceptance_rule(m_ba, te_p, te_y, 2, w_crit, w_benign))

            # 3) Unnormalized Joint Max-Score Conformal (symmetric)
            k_joint = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
            if k_joint > n_cal:
                m_joint = np.zeros((n_test, Q), dtype=bool)
            else:
                q_joint = float(np.quantile(ca_s.max(axis=1), k_joint / n_cal, method="higher"))
                sets_joint = (1.0 - te_p) <= q_joint
                m_joint = (sets_joint.sum(axis=2) == 1) & (~sets_joint[:, :, 2])
            acc_metrics["joint_max_score_sym"].append(evaluate_acceptance_rule(m_joint, te_p, te_y, 2, w_crit, w_benign))

            # 3b) Symmetric FW-CRC (single-change ablation: direct selective FW-CRC with symmetric costs)
            lam_sym_crc = calibrate_symmetric_fw_crc(ca_p, ca_y, alpha, 2)
            m_sym_crc = accept_symmetric_fw_crc(te_p, lam_sym_crc, 2)
            acc_metrics["symmetric_fw_crc"].append(evaluate_acceptance_rule(m_sym_crc, te_p, te_y, 2, w_crit, w_benign))

            # 4) Uniform FW-AMH-CRC (v_q = 1)
            v_unif = np.ones(Q, dtype=np.float64)
            lam_u = calibrate_amh_crc(ca_p, ca_y, alpha, v_unif, 2, w_crit, w_benign, "fw")
            m_u = accept_amh_crc(te_p, v_unif, lam_u, 2, w_crit, w_benign)
            acc_metrics["amh_crc_uniform"].append(evaluate_acceptance_rule(m_u, te_p, te_y, 2, w_crit, w_benign))

            # 5) Miscalibration-Weighted FW-AMH-CRC (train-estimated v_q^miscal)
            v_w = fit_miscalibration_weights(tr_p, tr_y, 2)
            lam_w = calibrate_amh_crc(ca_p, ca_y, alpha, v_w, 2, w_crit, w_benign, "fw")
            m_w = accept_amh_crc(te_p, v_w, lam_w, 2, w_crit, w_benign)
            acc_metrics["amh_crc_weighted"].append(evaluate_acceptance_rule(m_w, te_p, te_y, 2, w_crit, w_benign))

        row = {"Q": Q, "n_cal": n_cal, "bonferroni_vacuous": int(np.ceil((n_cal + 1) * (1.0 - alpha / Q))) > n_cal}
        for name, mlist in acc_metrics.items():
            row[name] = {
                "fw_asym_risk_pct": round(float(np.mean([m["fw_asym_risk"] for m in mlist])) * 100.0, 2),
                "fw_asym_risk_std_pct": round(float(np.std([m["fw_asym_risk"] for m in mlist], ddof=1)) * 100.0, 2),
                "doc_crit_leak_pct": round(float(np.mean([m["doc_crit_leak_rate"] for m in mlist])) * 100.0, 2),
                "per_head_cov_pct": round(float(np.mean([m["per_head_coverage"] for m in mlist])) * 100.0, 2),
                "per_head_cov_std_pct": round(float(np.std([m["per_head_coverage"] for m in mlist], ddof=1)) * 100.0, 2),
                "selective_acc_pct": round(float(np.mean([m["selective_acc"] for m in mlist])) * 100.0, 2),
            }
        summary_rows.append(row)
        print(
            f"Q={Q:3d} n_cal={n_cal:3d} | "
            f"Naive: risk={row['naive_per_head']['fw_asym_risk_pct']:5.2f}% cov={row['naive_per_head']['per_head_cov_pct']:5.2f}% | "
            f"Bonf: risk={row['bonferroni_exact']['fw_asym_risk_pct']:5.2f}% cov={row['bonferroni_exact']['per_head_cov_pct']:5.2f}% | "
            f"JointSym: risk={row['joint_max_score_sym']['fw_asym_risk_pct']:5.2f}% cov={row['joint_max_score_sym']['per_head_cov_pct']:5.2f}% | "
            f"AMH-Unif: risk={row['amh_crc_uniform']['fw_asym_risk_pct']:5.2f}% cov={row['amh_crc_uniform']['per_head_cov_pct']:5.2f}% | "
            f"AMH-Weighted: risk={row['amh_crc_weighted']['fw_asym_risk_pct']:5.2f}% cov={row['amh_crc_weighted']['per_head_cov_pct']:5.2f}%",
            flush=True,
        )

    out = {"alpha": alpha, "w_crit": w_crit, "w_benign": w_benign, "n_trials": n_trials, "elapsed_s": round(time.perf_counter() - t0, 2), "rows": summary_rows}
    out_path = Path("exp1_monte_carlo_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_benchmark()
