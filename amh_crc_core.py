"""
AMH-CRC: Asymmetric Multi-Head Conformal Risk Control.

Exact finite-sample implementation using left-continuous strict `<` acceptance:
    d_q(X; lambda) = I(v_q * r_q(X) < lambda)
so that:
  - lambda -> L(X, Y; lambda) is left-continuous, monotonically non-decreasing, bounded in [0, B]
  - L(X, Y; 0) = 0 unconditionally (even under float underflow r_q(X) == 0.0)
  - sup { lambda >= 0 : (sum_i L_i(lambda) + B) / (n + 1) <= alpha } is attained with exact
    finite-sample expectation guarantee E[L(X_{n+1}, Y_{n+1}; lambda_hat)] <= alpha (Theorem 1).

License: MIT (c) 2026 Carlo Maria Valla
"""
from __future__ import annotations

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
    Strictly train-only per-head miscalibration multiplier v_q > 0:
      v_q_tilde = clip((emp_crit_leak_q + eps) / (mean_pred_crit_q + eps), clip_min, clip_max)
      v_q = v_q_tilde / mean_j(v_j_tilde)
    Heads with fewer than `min_non_crit` non-critical training predictions default to v_q_tilde = 1.0.
    Estimated strictly outside calibration/test splits to preserve exact finite-sample exchangeability.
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


def calibrate_amh_crc(
    cal_probs: np.ndarray,      # [N_cal, Q, K]
    cal_y: np.ndarray,          # [N_cal, Q]
    alpha: float,
    head_weights: np.ndarray,   # [Q], fixed out-of-sample (v_q > 0)
    critical_class: int = 2,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
    doc_agg: str = "fw",        # "fw" (max_q l_q) or "avg" (mean_q l_q)
) -> float:
    """
    Exact O(N_cal * Q * log(N_cal * Q)) single-sweep supremum calibration for left-continuous
    strict `<` acceptance d_q(X; lambda) = I(v_q * r_q(X) < lambda):
      lambda_hat = sup { lambda >= 0 : (sum_i L(X_i, Y_i; lambda) + B) / (n + 1) <= alpha }.

    Under strict `<`, for any threshold lambda in (s_k, s_{k+1}], the active set is strictly
    those pairs with s_{i,q} <= s_k; therefore the left-continuous step function jumps ONLY
    strictly AFTER each breakpoint s_k, so the supremum over R_{>= 0} is attained at the
    largest breakpoint s_k (or +inf if even accepting all finite pairs stays <= alpha) where
    the loss right at s_k (i.e., strict `< s_k`) satisfies <= alpha.
    """
    if doc_agg not in ("fw", "avg"):
        raise ValueError(f"doc_agg must be 'fw' or 'avg', got {doc_agg!r}")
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

    # Per-(doc, head) potential loss if accepted
    pot_loss = compute_asymmetric_head_loss(
        np.ones((n_cal, Q), dtype=bool), preds, cal_y, critical_class, w_crit, w_benign
    )

    # Single-sweep event processing over finite scaled risks sorted ascending:
    # At lambda = s_val (strict `< s_val`), all events with scaled_risk < s_val are active.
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
    rhs_budget = alpha * (n_cal + 1.0) - B  # need total_doc_loss <= rhs_budget

    best_lam = 0.0
    m = len(order)
    idx = 0
    while idx < m:
        s_val = float(s_sorted[idx])
        # Under strict `< s_val`, active events are strictly those BEFORE this group => current total_doc_loss!
        if total_doc_loss <= rhs_budget:
            best_lam = s_val
        else:
            break
        # Now activate all events with scaled_risk == s_val (which take effect for any lambda > s_val)
        while idx < m and float(s_sorted[idx]) == s_val:
            d = int(doc_ids[idx])
            l_val = float(losses[idx])
            if l_val > 0.0:
                if doc_agg == "fw":
                    if l_val > doc_state[d]:
                        total_doc_loss += l_val - doc_state[d]
                        doc_state[d] = l_val
                else:
                    delta = l_val / float(Q)
                    doc_state[d] += delta
                    total_doc_loss += delta
            idx += 1

    # If even after activating ALL finite calibration pairs total_doc_loss <= rhs_budget,
    # return slightly above max finite calibration risk (still finite & safe vs predicted criticals).
    if idx == m and total_doc_loss <= rhs_budget:
        best_lam = float(np.nextafter(s_sorted[-1], np.inf))

    return best_lam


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
