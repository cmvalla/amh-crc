# AMH-CRC: Finite-Sample Asymmetric Multi-Head Conformal Risk Control for Selective Abstention

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-1.1.0-brightgreen.svg)](CITATION.cff)
[![Lean 4](https://img.shields.io/badge/Lean%204.37.1-0%20sorry-success.svg)](formal/AmhCrcProofs.lean)

**Author:** Carlo Maria Valla (Go Reply)

Official reproducible research code, machine-checked Lean 4 proofs, vector figures, and full paper ([`PAPER.md`](PAPER.md)) for **AMH-CRC** (*Asymmetric Multi-Head Conformal Risk Control*), a distribution-free finite-sample framework for selective abstention in correlated multi-head classifiers under asymmetric error costs.

---

## Core Theoretical & Empirical Highlights (`v1.1.0`)

- **Theorem 1a (Exact Finite-Sample Risk Control):** Guarantees $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda})] \le \alpha$ under arbitrary unknown cross-head dependence via an exact single-sweep $O(n_{\text{cal}} Q \log(n_{\text{cal}} Q))$ calibration algorithm (`calibrate_amh_crc`).
- **Theorem 1b (Tightness Lower Bound):** Proves non-conservativity $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda})] \ge \alpha - \frac{2B}{n+1}$ under continuous non-tied scores.
- **Theorem 2 ($Q$-Independent Non-Vacuity):** Remains non-vacuous for all $n_{\text{cal}} \ge B/\alpha - 1$ regardless of $Q$ (whereas exact Bonferroni is vacuous for all $n_{\text{cal}} < Q B/\alpha - 1$).
- **Corollary 1 (Chernoff–KL PAC-AMH-CRC):** High-probability $(1-\delta)$ RCPS extension that stays non-vacuous even at $n_{\text{cal}}=61, \alpha=0.05, \delta=0.05$, keeping the 95th-percentile risk strictly below $\alpha$ across all three real benchmarks.
- **Lean 4.37.1 Formal Verification (`0 sorry`):** [`formal/AmhCrcProofs.lean`](formal/AmhCrcProofs.lean) mechanically verifies Lemma 1, dense rational left-continuity on $\mathbb{Q}_{\ge 0}$, permutation invariance (`List.Perm`), single-sweep soundness & optimality, Theorem 2, and Proposition 1 with zero external dependencies.

### Summary of Real-World Results (500 Exchangeable Re-Splits, Raw Softmax)

| Benchmark | Heads / Classes | Target $\alpha$ | Symmetric FW-CRC *(1-change)* | AMH-CRC Miscal-Weighted *(Ours)* | PAC-AMH-CRC *(1-δ=0.95)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ContractNLI-Long** (3 seeds) | $Q=17, K=3$ | `0.05` | `5.60%` cov (`1.35%` risk) | **`42.03%` cov** (`4.55%` risk) | `5.03%` cov (`p95 = 0.16% ≤ 5%`) |
| **ContractNLI-Long** (3 seeds) | $Q=17, K=3$ | `0.10` | `9.89%` cov (`3.11%` risk) | **`57.35%` cov** (`9.86%` risk) | `34.48%` cov (`p95 = 7.35% ≤ 10%`) |
| **HelpSteer2** ($n_{\text{test}}=4{,}000$) | $Q=5, K=5$ | `0.05` | `4.41%` cov (`0.33%` risk) | **`71.58%` cov** (`4.92%` risk) | `61.16%` cov (`p95 = 4.27% ≤ 5%`) |
| **HelpSteer2** ($n_{\text{test}}=4{,}000$) | $Q=5, K=5$ | `0.10` | `8.83%` cov (`0.61%` risk) | **`93.87%` cov** (`10.06%` risk) | `85.87%` cov (`p95 = 9.30% ≤ 10%`) |
| **GoEmotions** ($n_{\text{test}}=5{,}427$) | $Q=28, K=2$ | `0.05` | `62.61%` cov (`4.98%` risk) | **`63.44%` cov** (`4.99%` risk; `+24.65 pp` vs Bonf) | `54.29%` cov (`p95 = 4.55% ≤ 5%`) |

---

## Reproducing All Experiments & Proofs

```bash
pip install -r requirements.txt

# 1. Deterministic unit tests (9 tests incl. brute-force equivalence & PAC-RCPS)
pytest -v test_amh_crc.py

# 2. Machine-checked Lean 4 formal proofs (zero sorry, zero dependencies)
lean formal/AmhCrcProofs.lean

# 3. Synthetic Monte Carlo (Exp 1) & Heterogeneous Miscalibration Stress Test (Exp 2)
python exp1_monte_carlo.py
python exp2_miscalibration_stress.py

# 4. Real Multi-Head NLP Benchmarks (Exp 3: ContractNLI-Long + GoEmotions; Exp 4: HelpSteer2)
python exp3_real_datasets_amh_crc.py
python exp4_helpsteer2_amh_crc.py

# 5. Regenerate vector SVG/PNG figures
python generate_figures.py
```

---

## Citation

If you use this work, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{valla2026amhcrc,
  author  = {Valla, Carlo Maria},
  title   = {AMH-CRC: Finite-Sample Asymmetric Multi-Head Conformal Risk Control for Selective Abstention},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/cmvalla/amh-crc}
}
```
