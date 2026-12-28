"""
AMH-CRC: Asymmetric Multi-Head Conformal Risk Control.

Exact finite-sample implementation using left-continuous strict `<` acceptance:
    d_q(X; lambda) = I(v_q * r_q(X) < lambda)
so that:
  - lambda -> L_FW(X, Y; lambda) is left-continuous, monotonically non-decreasing, bounded in [0, B]
  - L_FW(X, Y; 0) = 0 unconditionally (even under float underflow r_q(X) == 0.0)
  - sup { lambda >= 0 : (sum_i L_FW(X_i, Y_i; lambda) + B) / (n + 1) <= alpha } is attained with
    exact finite-sample expectation guarantee E[L_FW(X_{n+1}, Y_{n+1}; lambda_hat)] <= alpha (Theorem 1).

Also provides:
  - `calibrate_symmetric_fw_crc`: single-change ablation (direct selective FW-CRC with symmetric costs)
  - `calibrate_bonferroni_asym_crc`: single-change ablation (per-head asymmetric CRC at alpha / Q)
  - `calibrate_pac_amh_crc`: high-probability (1 - delta) PAC-RCPS variant via exact Chernoff-KL UCB

License: MIT (c) 2026 Carlo Maria Valla
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def compute_elkan_risk_scores(
    probs: np.ndarray,      # [N, Q, K]
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes per-head predicted class y_hat [N, Q] and Elkan Bayes asymmetric risk score r_q(x) [N, Q]:
      r_q(x) = w_crit * p_q(c* | x) + w_benign * (1 - p_q(y_hat | x) - p_q(c* | x))
    (for y_hat != c*; if y_hat == c*, head never short-circuits, so risk is +inf).
    """
    if probs.ndim != 3:
        raise ValueError(f"Expected 3D probs [N, Q, K], got shape {probs.shape}")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Non-finite values in probs")
    if w_crit < 0.0 or w_benign < 0.0 or max(w_crit, w_benign) <= 0.0:
        raise ValueError(f"Invalid cost weights: w_crit={w_crit}, w_benign={w_benign}")

    preds = probs.argmax(axis=2)
    p_crit = probs[:, :, critical_class]
    p_hat = probs.max(axis=2)
    p_other_err = np.clip(1.0 - p_hat - p_crit, 0.0, 1.0)
    risk = w_crit * p_crit + w_benign * p_other_err
    risk = np.where(preds == critical_class, np.inf, risk)
    return preds, risk


def compute_asymmetric_head_loss(
    accept_mask: np.ndarray,  # [N, Q] bool
    preds: np.ndarray,        # [N, Q]
    y_true: np.ndarray,       # [N, Q]
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> np.ndarray:
    """Bounded per-head asymmetric selective loss l_q(x, y_q) in [0, B], B = max(w_crit, w_benign)."""
    is_crit_leak = accept_mask & (y_true == critical_class)
    is_benign_err = accept_mask & (y_true != critical_class) & (preds != y_true)
    return np.where(is_crit_leak, w_crit, np.where(is_benign_err, w_benign, 0.0))


def fit_miscalibration_weights(
    train_probs: np.ndarray,   # [N_tr, Q, K]
    train_y: np.ndarray,       # [N_tr, Q]
    critical_class: int = 2,
    eps: float = 1e-3,
    clip_min: float = 0.25,
    clip_max: float = 20.0,
    min_non_crit: int = 10,
) -> np.ndarray:
    """
    Strictly out-of-calibration per-head miscalibration multiplier v_q > 0:
      v_q_tilde = clip((emp_crit_leak_q + eps) / (mean_pred_crit_q + eps), clip_min, clip_max)
      v_q = v_q_tilde / mean_j(v_j_tilde)
    Heads with fewer than `min_non_crit` non-critical predictions default to v_q_tilde = 1.0.
    Estimated strictly outside calibration/test splits (preferably on held-out auxiliary data
    not memorized by gradient descent) to preserve exact finite-sample exchangeability.
    """
    preds = train_probs.argmax(axis=2)
    non_crit = preds != critical_class
    Q = train_probs.shape[1]
    v = np.ones(Q, dtype=np.float64)
    for q in range(Q):
        m = non_crit[:, q]
        if int(m.sum()) < min_non_crit:
            continue
        emp_leak = float((train_y[m, q] == critical_class).mean())
        pred_crit = float(train_probs[m, q, critical_class].mean())
        v[q] = np.clip((emp_leak + eps) / (pred_crit + eps), clip_min, clip_max)
    return v / np.mean(v)


def _sweep_fw_supremum(
    scaled_risk: np.ndarray,  # [N_cal, Q]
    pot_loss: np.ndarray,     # [N_cal, Q]
    rhs_budget: float,
) -> float:
    """
    Exact O(N_cal * Q * log(N_cal * Q)) single-sweep solver for:
      sup { lambda >= 0 : sum_{i=1}^{N_cal} max_{q} I(s_{i,q} < lambda) * pot_loss_{i,q} <= rhs_budget }.
    Returns exact +inf if even activating all finite calibration pairs stays <= rhs_budget.
    """
    if rhs_budget < 0.0:
        return 0.0

    n_cal, Q = scaled_risk.shape
    flat_s = scaled_risk.reshape(-1)
    finite_idx = np.flatnonzero(np.isfinite(flat_s))
    if finite_idx.size == 0:
        return 0.0

    order = finite_idx[np.argsort(flat_s[finite_idx], kind="mergesort")]
    doc_ids = order // Q
    losses = pot_loss.reshape(-1)[order]
    s_sorted = flat_s[order]

    doc_state = np.zeros(n_cal, dtype=np.float64)
    total_doc_loss = 0.0

    best_lam = 0.0
    m = len(order)
    idx = 0
    while idx < m:
        s_val = float(s_sorted[idx])
        # Under strict `< s_val`, active events are strictly those BEFORE this group => current total_doc_loss
        if total_doc_loss <= rhs_budget:
            best_lam = s_val
        else:
            break
        # Activate all events with scaled_risk == s_val (effective for any lambda > s_val)
        while idx < m and float(s_sorted[idx]) == s_val:
            d = int(doc_ids[idx])
            l_val = float(losses[idx])
            if l_val > doc_state[d]:
                total_doc_loss += l_val - doc_state[d]
                doc_state[d] = l_val
            idx += 1

    # Exact supremum over R_{>= 0}: if all finite calibration pairs stay <= rhs_budget,
    # any finite lambda > s_max is feasible, so sup = +inf (predicted criticals still have r_q = +inf
    # and are never accepted because inf < inf is False).
    if idx == m and total_doc_loss <= rhs_budget:
        return float(np.inf)

    return best_lam


def calibrate_amh_crc(
    cal_probs: np.ndarray,      # [N_cal, Q, K]
    cal_y: np.ndarray,          # [N_cal, Q]
    alpha: float,
    head_weights: np.ndarray,   # [Q], fixed out-of-sample (v_q > 0)
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
    doc_agg: str = "fw",
) -> float:
    """
    Exact O(N_cal * Q * log(N_cal * Q)) single-sweep supremum calibration for left-continuous
    strict `<` acceptance d_q(X; lambda) = I(v_q * r_q(X) < lambda):
      lambda_hat = sup { lambda >= 0 : (sum_i L_FW(X_i, Y_i; lambda) + B) / (n + 1) <= alpha }.
    """
    if doc_agg != "fw":
        raise ValueError(f"doc_agg must be 'fw', got {doc_agg!r}")
    n_cal, Q, _ = cal_probs.shape
    B = float(max(w_crit, w_benign))
    if not (0.0 < alpha < B):
        raise ValueError(f"alpha must be in (0, B={B}), got {alpha}")
    if head_weights.shape != (Q,) or not np.all(np.isfinite(head_weights)) or np.any(head_weights <= 0.0):
        raise ValueError("head_weights must be finite strictly positive array of shape (Q,)")

    # Vacuous check: at lambda = 0, strict `< 0` accepts nothing => empirical loss = 0
    if B / (n_cal + 1.0) > alpha:
        return 0.0

    preds, risk = compute_elkan_risk_scores(cal_probs, critical_class, w_crit, w_benign)
    scaled_risk = risk * head_weights[None, :]  # [N_cal, Q]
    pot_loss = compute_asymmetric_head_loss(
        np.ones((n_cal, Q), dtype=bool), preds, cal_y, critical_class, w_crit, w_benign
    )
    rhs_budget = alpha * (n_cal + 1.0) - B
    return _sweep_fw_supremum(scaled_risk, pot_loss, rhs_budget)


def accept_amh_crc(
    probs: np.ndarray,
    head_weights: np.ndarray,
    lam: float,
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> np.ndarray:
    """Applies the left-continuous strict `<` acceptance rule d_q(X; lam) = I(v_q * r_q(X) < lam)."""
    _, risk = compute_elkan_risk_scores(probs, critical_class, w_crit, w_benign)
    return (risk * head_weights[None, :]) < lam


def calibrate_symmetric_fw_crc(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float,
    critical_class: int = 2,
) -> float:
    """
    Single-change ablation baseline: direct selective Family-Wise CRC with symmetric costs
    (w_crit = w_benign = 1.0, so r_q(X) = 1 - max_k p_q(k | X) for y_hat != c*, +inf otherwise).
    Isolates the gain of Elkan asymmetric scoring from the shift to direct selective CRC.
    """
    Q = cal_probs.shape[1]
    return calibrate_amh_crc(
        cal_probs,
        cal_y,
        alpha=alpha,
        head_weights=np.ones(Q, dtype=np.float64),
        critical_class=critical_class,
        w_crit=1.0,
        w_benign=1.0,
        doc_agg="fw",
    )


def accept_symmetric_fw_crc(
    probs: np.ndarray,
    lam: float,
    critical_class: int = 2,
) -> np.ndarray:
    Q = probs.shape[1]
    return accept_amh_crc(
        probs,
        head_weights=np.ones(Q, dtype=np.float64),
        lam=lam,
        critical_class=critical_class,
        w_crit=1.0,
        w_benign=1.0,
    )


def calibrate_bonferroni_asym_crc(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float,
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> np.ndarray:
    """
    Single-change ablation baseline: per-head asymmetric Elkan CRC calibrated independently
    at Bonferroni level alpha / Q. Isolates the gain of Joint FW aggregation vs. Bonferroni.
    Vacuous (returns all zeros) whenever n_cal < Q * B / alpha - 1.
    """
    Q = cal_probs.shape[1]
    alpha_q = alpha / float(Q)
    v_one = np.ones(1, dtype=np.float64)
    lambdas = np.zeros(Q, dtype=np.float64)
    for q in range(Q):
        lambdas[q] = calibrate_amh_crc(
            cal_probs[:, q : q + 1, :],
            cal_y[:, q : q + 1],
            alpha=alpha_q,
            head_weights=v_one,
            critical_class=critical_class,
            w_crit=w_crit,
            w_benign=w_benign,
            doc_agg="fw",
        )
    return lambdas


def accept_bonferroni_asym_crc(
    probs: np.ndarray,
    lambdas: np.ndarray,  # [Q]
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> np.ndarray:
    _, risk = compute_elkan_risk_scores(probs, critical_class, w_crit, w_benign)
    return risk < lambdas[None, :]


def _bernoulli_kl(p: float, q: float) -> float:
    """KL(Bernoulli(p) || Bernoulli(q)) for 0 <= p <= q < 1."""
    if p <= 0.0:
        return -math.log(max(1.0 - q, 1e-300))
    if p >= q:
        return 0.0
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def compute_kl_pac_max_mean(alpha_norm: float, n_cal: int, delta: float = 0.05) -> float:
    """
    Exact Chernoff-KL RCPS upper-confidence inversion for bounded losses Z_i = L_i / B in [0, 1].
    By convexity of exp(t*Z) on [0, 1], E[exp(t*Z)] <= (1 - mu) + mu*exp(t), so
      P(hat_mu <= p | mu > alpha_norm) <= exp(-n * KL(p || alpha_norm)).
    Returns the largest empirical mean p in [0, alpha_norm] satisfying n * KL(p || alpha_norm) >= ln(1/delta),
    or -1.0 if even p = 0 cannot achieve confidence 1 - delta (i.e. (1 - alpha_norm)^n > delta).
    """
    if not (0.0 < alpha_norm < 1.0):
        raise ValueError(f"alpha_norm must be in (0, 1), got {alpha_norm}")
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    if n_cal <= 0:
        return -1.0

    rhs = math.log(1.0 / delta)
    if n_cal * _bernoulli_kl(0.0, alpha_norm) < rhs:
        return -1.0

    lo, hi = 0.0, alpha_norm
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if n_cal * _bernoulli_kl(mid, alpha_norm) >= rhs:
            lo = mid
        else:
            hi = mid
    return lo


def calibrate_pac_amh_crc(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    alpha: float,
    delta: float,
    head_weights: np.ndarray,
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> float:
    """
    High-probability (1 - delta) PAC-AMH-CRC via monotone Risk-Controlling Prediction Sets
    (Bates et al., 2021) with exact Chernoff-KL upper confidence bound on bounded [0, B] losses:
      P_{D_cal}( E[L_FW(X_test, Y_test; lambda_pac) | D_cal] <= alpha ) >= 1 - delta.
    """
    n_cal, Q, _ = cal_probs.shape
    B = float(max(w_crit, w_benign))
    if not (0.0 < alpha < B):
        raise ValueError(f"alpha must be in (0, B={B}), got {alpha}")
    if head_weights.shape != (Q,) or not np.all(np.isfinite(head_weights)) or np.any(head_weights <= 0.0):
        raise ValueError("head_weights must be finite strictly positive array of shape (Q,)")

    max_norm_mean = compute_kl_pac_max_mean(alpha / B, n_cal, delta)
    if max_norm_mean < 0.0:
        return 0.0

    preds, risk = compute_elkan_risk_scores(cal_probs, critical_class, w_crit, w_benign)
    scaled_risk = risk * head_weights[None, :]
    pot_loss = compute_asymmetric_head_loss(
        np.ones((n_cal, Q), dtype=bool), preds, cal_y, critical_class, w_crit, w_benign
    )
    rhs_budget = max_norm_mean * B * float(n_cal)
    return _sweep_fw_supremum(scaled_risk, pot_loss, rhs_budget)


def evaluate_acceptance_rule(
    accept_mask: np.ndarray,  # [N_test, Q] bool
    probs: np.ndarray,        # [N_test, Q, K]
    y_true: np.ndarray,       # [N_test, Q]
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> Dict[str, float]:
    preds = probs.argmax(axis=2)
    hl = compute_asymmetric_head_loss(accept_mask, preds, y_true, critical_class, w_crit, w_benign)
    fw_risk = float(hl.max(axis=1).mean())
    avg_risk = float(hl.mean(axis=1).mean())
    cov = float(accept_mask.mean())
    n_acc = int(accept_mask.sum())
    sel_acc = float((preds[accept_mask] == y_true[accept_mask]).mean()) if n_acc > 0 else 1.0
    crit_leaks = int((accept_mask & (y_true == critical_class)).sum())
    doc_crit_leak_rate = float((accept_mask & (y_true == critical_class)).any(axis=1).mean())
    return {
        "fw_asym_risk": fw_risk,
        "avg_asym_risk": avg_risk,
        "doc_crit_leak_rate": doc_crit_leak_rate,
        "per_head_coverage": cov,
        "selective_acc": sel_acc,
        "crit_leaks": float(crit_leaks),
    }
