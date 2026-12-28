"""Deterministic unit tests for AMH-CRC mathematical invariants and fail-fast guards."""
import numpy as np
import pytest

from amh_crc_core import (
    accept_amh_crc,
    calibrate_amh_crc,
    compute_elkan_risk_scores,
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


def test_predicted_critical_class_never_accepted():
    probs = np.array([[[0.05, 0.05, 0.90], [0.95, 0.04, 0.01]]])
    _, risk = compute_elkan_risk_scores(probs, critical_class=2)
    assert np.isinf(risk[0, 0])
    acc = accept_amh_crc(probs, np.ones(2), lam=10.0, critical_class=2)
    assert acc[0, 0] is np.bool_(False)
    assert acc[0, 1] is np.bool_(True)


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
