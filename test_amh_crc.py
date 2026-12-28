"""Deterministic unit tests for AMH-CRC mathematical invariants, baselines, PAC-RCPS, and fail-fast guards."""
import numpy as np
import pytest

from amh_crc_core import (
    accept_amh_crc,
    accept_bonferroni_asym_crc,
    accept_symmetric_fw_crc,
    calibrate_amh_crc,
    calibrate_bonferroni_asym_crc,
    calibrate_pac_amh_crc,
    calibrate_symmetric_fw_crc,
    compute_asymmetric_head_loss,
    compute_elkan_risk_scores,
    compute_kl_pac_max_mean,
    fit_miscalibration_weights,
)


def test_strict_lt_vacuous_under_float_underflow():
    # Even when r_q(X) == 0.0 exactly (float underflow), lam = 0.0 must accept NOTHING (L(X,Y;0)=0).
    probs = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])  # [1, 2, 3]
    weights = np.ones(2)
    acc = accept_amh_crc(probs, weights, lam=0.0, critical_class=2)
    assert not acc.any()


def test_vacuous_fallback_when_n_cal_too_small():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([2.0, 2.0, 0.5], size=(5, 4))
    y = np.zeros((5, 4), dtype=int)
    # B / (n_cal + 1) = 1 / 6 = 0.1667 > alpha = 0.10 => must return 0.0
    lam = calibrate_amh_crc(probs, y, alpha=0.10, head_weights=np.ones(4), doc_agg="fw")
    assert lam == 0.0


def test_exact_supremum_returns_inf_when_all_finite_pairs_under_budget():
    # Zero errors on all n_cal=20 documents => even accepting all finite pairs has loss 0 <= rhs_budget => sup = +inf.
    probs = np.zeros((20, 3, 3))
    probs[:, :, 0] = 0.90
    probs[:, :, 1] = 0.08
    probs[:, :, 2] = 0.02
    y = np.zeros((20, 3), dtype=int)
    lam = calibrate_amh_crc(probs, y, alpha=0.10, head_weights=np.ones(3))
    assert np.isinf(lam) and lam > 0
    # Predicted criticals still have r_q = +inf and are NEVER accepted (inf < inf is False)
    test_p = np.array([[[0.05, 0.05, 0.90], [0.60, 0.30, 0.10], [0.95, 0.04, 0.01]]])
    acc = accept_amh_crc(test_p, np.ones(3), lam=lam, critical_class=2)
    assert acc[0, 0] is np.bool_(False)
    assert acc[0, 1] is np.bool_(True)
    assert acc[0, 2] is np.bool_(True)


def test_predicted_critical_class_never_accepted():
    probs = np.array([[[0.05, 0.05, 0.90], [0.95, 0.04, 0.01]]])
    _, risk = compute_elkan_risk_scores(probs, critical_class=2)
    assert np.isinf(risk[0, 0])
    acc = accept_amh_crc(probs, np.ones(2), lam=10.0, critical_class=2)
    assert acc[0, 0] is np.bool_(False)
    assert acc[0, 1] is np.bool_(True)


def test_single_sweep_matches_brute_force_with_ties():
    rng = np.random.default_rng(7)
    for trial in range(40):
        n_cal, Q = 18, 5
        probs = rng.dirichlet([1.5, 1.5, 0.6], size=(n_cal, Q))
        # Inject exact ties in probabilities
        probs[1, :, :] = probs[0, :, :]
        y = rng.choice(3, size=(n_cal, Q), p=[0.45, 0.40, 0.15])
        v = rng.uniform(0.5, 2.0, size=Q)
        alpha = 0.12

        lam_sweep = calibrate_amh_crc(probs, y, alpha=alpha, head_weights=v, critical_class=2)

        # Brute-force evaluation at every unique breakpoint + +inf
        preds, risk = compute_elkan_risk_scores(probs, critical_class=2)
        sr = risk * v[None, :]
        candidates = sorted(set(sr[np.isfinite(sr)].tolist())) + [float(np.inf)]
        lam_bf = 0.0
        for cand in candidates:
            acc = sr < cand
            hl = compute_asymmetric_head_loss(acc, preds, y, critical_class=2)
            if float(hl.max(axis=1).sum()) <= alpha * (n_cal + 1.0) - 1.0:
                lam_bf = cand
        assert lam_sweep == lam_bf, f"Trial {trial}: sweep={lam_sweep} != bf={lam_bf}"


def test_single_change_ablation_baselines():
    rng = np.random.default_rng(123)
    probs = rng.dirichlet([2.0, 2.0, 0.4], size=(40, 6))
    y = rng.choice(3, size=(40, 6), p=[0.45, 0.45, 0.10])

    # Symmetric FW-CRC
    lam_sym = calibrate_symmetric_fw_crc(probs, y, alpha=0.10, critical_class=2)
    m_sym = accept_symmetric_fw_crc(probs, lam_sym, critical_class=2)
    assert m_sym.shape == (40, 6)

    # Bonferroni Asym-CRC at alpha=0.10, Q=6 => n_cal=40 < 6/0.10 - 1 = 59 => strictly vacuous!
    lams_bonf = calibrate_bonferroni_asym_crc(probs, y, alpha=0.10, critical_class=2)
    assert np.all(lams_bonf == 0.0)
    assert not accept_bonferroni_asym_crc(probs, lams_bonf, critical_class=2).any()


def test_pac_amh_crc_kl_ucb_is_conservative_and_nonvacuous_at_n61():
    # At n=61, alpha=0.05, delta=0.05: (1 - 0.05)^61 = 0.0437 < 0.05 => non-vacuous!
    p_max = compute_kl_pac_max_mean(0.05, 61, delta=0.05)
    assert 0.0 <= p_max < 0.05

    rng = np.random.default_rng(42)
    probs = rng.dirichlet([3.0, 2.5, 0.2], size=(120, 5))
    y = rng.choice(3, size=(120, 5), p=[0.50, 0.45, 0.05])
    v = np.ones(5)
    lam_crc = calibrate_amh_crc(probs, y, alpha=0.10, head_weights=v, critical_class=2)
    lam_pac = calibrate_pac_amh_crc(probs, y, alpha=0.10, delta=0.05, head_weights=v, critical_class=2)
    # High-probability PAC threshold must be <= expectation CRC threshold
    assert lam_pac <= lam_crc


def test_fail_fast_guards():
    probs = np.full((15, 3, 3), 1.0 / 3.0)
    y = np.zeros((15, 3), dtype=int)
    with pytest.raises(ValueError, match="doc_agg"):
        calibrate_amh_crc(probs, y, alpha=0.10, head_weights=np.ones(3), doc_agg="invalid")
    with pytest.raises(ValueError, match="alpha"):
        calibrate_amh_crc(probs, y, alpha=1.5, head_weights=np.ones(3))
    with pytest.raises(ValueError, match="head_weights"):
        calibrate_amh_crc(probs, y, alpha=0.10, head_weights=np.array([1.0, 0.0, 1.0]))


def test_miscalibration_weights_upweight_overconfident_head():
    # Head 0 well-calibrated; Head 1 predicts p_crit=0.01 while true crit rate is 0.40
    n = 100
    probs = np.zeros((n, 2, 3))
    probs[:, 0, :] = [0.90, 0.08, 0.02]
    probs[:, 1, :] = [0.95, 0.04, 0.01]
    y = np.zeros((n, 2), dtype=int)
    y[:2, 0] = 2   # 2% actual vs 2% predicted
    y[:40, 1] = 2  # 40% actual vs 1% predicted
    v = fit_miscalibration_weights(probs, y, critical_class=2)
    assert v[1] > v[0] * 5.0
    assert abs(v.mean() - 1.0) < 1e-6
