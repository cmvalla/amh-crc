#!/usr/bin/env python3
"""
Experiment 2 (Heterogeneous Per-Head Miscalibration Stress Test):
  Demonstrates the exact regime where `AMH-Weighted` (with strictly out-of-sample
  train-estimated per-head weights v_q) strictly dominates `AMH-Uniform`:
  when a subset of heads suffers severe overconfidence (miscalibration T_q < 1),
  raw Elkan scores r_q(X) on those heads underestimate true critical risk, forcing
  `AMH-Uniform` to tighten lambda globally and sacrifice coverage on well-calibrated heads.

  Using `v_q = fit_miscalibration_weights(tr_p, tr_y)` (estimated strictly on train: ratio of
  empirical critical-error rate to mean predicted critical probability, clipped to [0.25, 20.0])
  restores high coverage on well-calibrated heads while preserving exact finite-sample
  exchangeability (Theorem 1).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from amh_crc_core import (
    accept_amh_crc,
    calibrate_amh_crc,
    evaluate_acceptance_rule,
    fit_miscalibration_weights,
)


def sample_miscalibrated_multihead(
    rng: np.random.Generator,
    n_docs: int,
    Q: int,
    head_noise: np.ndarray,
    head_temp: np.ndarray,  # <1 => overconfident!
    rho: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    z_doc = rng.normal(0.0, 1.0, size=(n_docs, 1, 1))
    priors = np.array([0.45, 0.43, 0.12])
    y = rng.choice(3, size=(n_docs, Q), p=priors)
    signal = np.zeros((n_docs, Q, 3), dtype=np.float64)
    signal[np.arange(n_docs)[:, None], np.arange(Q)[None, :], y] = 2.6
    eps_indep = rng.normal(0.0, 1.0, size=(n_docs, Q, 3))
    noise = (np.sqrt(rho) * z_doc + np.sqrt(1.0 - rho) * eps_indep) * head_noise[None, :, None]
    logits = (signal + noise) / head_temp[None, :, None]
    logits -= logits.max(axis=2, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=2, keepdims=True)
    return probs, y


def main() -> None:
    t0 = time.perf_counter()
    alpha = 0.10
    w_crit, w_benign = 1.0, 0.02
    n_trials = 200
    n_train = 400
    n_test = 300

    rows = []
    for Q, n_cal in [(17, 61), (50, 61), (100, 61), (100, 500)]:
        rng = np.random.default_rng(2000 + Q * 10 + n_cal)
        # 70% clean well-calibrated heads, 30% noisy & severely overconfident heads (T=0.30)
        n_easy = int(0.7 * Q)
        head_noise = np.where(np.arange(Q) < n_easy, 0.35, 1.45)
        head_temp = np.where(np.arange(Q) < n_easy, 1.0, 0.30)

        m_unif, m_miscal = [], []
        for _ in range(n_trials):
            tr_p, tr_y = sample_miscalibrated_multihead(rng, n_train, Q, head_noise, head_temp)
            ca_p, ca_y = sample_miscalibrated_multihead(rng, n_cal, Q, head_noise, head_temp)
            te_p, te_y = sample_miscalibrated_multihead(rng, n_test, Q, head_noise, head_temp)

            v_u = np.ones(Q, dtype=np.float64)
            lam_u = calibrate_amh_crc(ca_p, ca_y, alpha, v_u, 2, w_crit, w_benign, "fw")
            m_unif.append(evaluate_acceptance_rule(accept_amh_crc(te_p, v_u, lam_u, 2, w_crit, w_benign), te_p, te_y, 2, w_crit, w_benign))

            v_m = fit_miscalibration_weights(tr_p, tr_y, 2)
            lam_m = calibrate_amh_crc(ca_p, ca_y, alpha, v_m, 2, w_crit, w_benign, "fw")
            m_miscal.append(evaluate_acceptance_rule(accept_amh_crc(te_p, v_m, lam_m, 2, w_crit, w_benign), te_p, te_y, 2, w_crit, w_benign))

        ru = round(float(np.mean([m["fw_asym_risk"] for m in m_unif])) * 100.0, 2)
        ru_s = round(float(np.std([m["fw_asym_risk"] for m in m_unif], ddof=1)) * 100.0, 2)
        cu = round(float(np.mean([m["per_head_coverage"] for m in m_unif])) * 100.0, 2)
        cu_s = round(float(np.std([m["per_head_coverage"] for m in m_unif], ddof=1)) * 100.0, 2)
        rm = round(float(np.mean([m["fw_asym_risk"] for m in m_miscal])) * 100.0, 2)
        rm_s = round(float(np.std([m["fw_asym_risk"] for m in m_miscal], ddof=1)) * 100.0, 2)
        cm = round(float(np.mean([m["per_head_coverage"] for m in m_miscal])) * 100.0, 2)
        cm_s = round(float(np.std([m["per_head_coverage"] for m in m_miscal], ddof=1)) * 100.0, 2)
        rows.append({
            "Q": Q,
            "n_cal": n_cal,
            "amh_uniform": {"fw_asym_risk_pct": ru, "fw_asym_risk_std_pct": ru_s, "per_head_cov_pct": cu, "per_head_cov_std_pct": cu_s},
            "amh_miscal_weighted": {"fw_asym_risk_pct": rm, "fw_asym_risk_std_pct": rm_s, "per_head_cov_pct": cm, "per_head_cov_std_pct": cm_s, "cov_gain_pp": round(cm - cu, 2)},
        })
        print(
            f"Q={Q:3d} n_cal={n_cal:3d} | AMH-Uniform: risk={ru:5.2f}+/-{ru_s:4.2f}% cov={cu:5.2f}+/-{cu_s:4.2f}% | "
            f"AMH-MiscalWeighted: risk={rm:5.2f}+/-{rm_s:4.2f}% cov={cm:5.2f}+/-{cm_s:4.2f}% (gain={cm - cu:+.2f} pp)",
            flush=True,
        )

    Path("exp2_miscalibration_results.json").write_text(
        json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "rows": rows}, indent=2)
    )


if __name__ == "__main__":
    main()
