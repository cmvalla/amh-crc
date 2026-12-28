# AMH-CRC: Finite-Sample Asymmetric Multi-Head Conformal Risk Control for Selective Abstention

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Lean 4 Verified](https://img.shields.io/badge/Lean%204.37.1-0%20sorry-brightgreen.svg)](formal/AmhCrcProofs.lean)

Self-contained reference implementation, proofs, and reproducible benchmarks for **AMH-CRC** (*Asymmetric Multi-Head Conformal Risk Control*), a distribution-free post-hoc selective abstention framework for multi-head classifiers under asymmetric error costs and arbitrary cross-head dependence.

See the full manuscript in **[PAPER.md](PAPER.md)**.

## Key Results

| Experiment | Regime | Baseline | **AMH-CRC (Ours)** |
| :--- | :--- | :--- | :--- |
| **Monte Carlo ($Q=100, n_{\text{cal}}=61, \alpha=10\%$)** | Correlated 3-class heads | Naive: `19.18%` risk *(violates)*; Bonferroni: `0.00%` cov *(vacuous)*; Joint Sym.: `52.63%` cov | **`9.25% <= 10%` risk**, **`84.05%` cov** (`+31.42 pp` vs Sym.) |
| **Heterogeneous Miscalibration ($Q=100, n_{\text{cal}}=500$)** | 30% overconfident heads ($T_q=0.30$) | AMH-Uniform: `35.13%` cov | **AMH-MiscalWeighted: `72.10%` cov** (**`+36.97 pp`**) at `9.83% <= 10%` risk |
| **ContractNLI-Long ($Q=17, n_{\text{cal}}=61, \alpha=5\%$)** | Full NDAs, raw exchangeable softmax | Bonferroni: `0.00%` cov; Joint Sym.: `0.19%` cov; Pure Elkan: `11.38%` risk *(violates)* | **`40.08%` cov** (`+39.89 pp` vs Sym.), **`1.53% <= 5%` risk**, **`0` critical leaks** |
| **GoEmotions ($Q=28, n_{\text{cal}}=1,000, n_{\text{test}}=5,427$)** | Binary multi-label, raw softmax | Naive: `36.83%` risk *(violates)*; Pure Elkan: `11.04%` risk *(violates)*; Bonf.: `40.58%` cov | **`60.91%` cov** (`+20.33 pp` vs Bonf.), **`3.76% <= 5%` risk**, `99.77%` sel. acc |

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run unit tests for mathematical invariants & fail-fast guards
pytest -q test_amh_crc.py

# 2. Experiment 1: Correlated Multi-Head Monte Carlo (Q in {5, 17, 50, 100}, 200 trials, CPU ~15s)
python exp1_monte_carlo.py

# 3. Experiment 2: Heterogeneous Per-Head Miscalibration Stress Test (200 trials, CPU ~15s)
python exp2_miscalibration_stress.py

# 4. Experiment 3: Real Multi-Head NLP Benchmarks (ContractNLI-Long Q=17 + GoEmotions Q=28)
python exp3_real_datasets_amh_crc.py
```

## Repository Contents

- `formal/AmhCrcProofs.lean` — Machine-checked **Lean 4.37.1** formal proofs (`0 sorry`, zero external dependencies) verifying Lemma 1, Theorem 1 core finite-sample inequality, Theorem 2 non-vacuity vs. Bonferroni, and Proposition 1 (`lean formal/AmhCrcProofs.lean`).
- `amh_crc_core.py` — Exact single-sweep $O(n_{\text{cal}} Q \log(n_{\text{cal}} Q))$ left-continuous AMH-CRC calibration (`calibrate_amh_crc`), acceptance (`accept_amh_crc`), Elkan Bayes risk scores, and train-only `fit_miscalibration_weights`.
- `test_amh_crc.py` — Deterministic unit tests for Theorem 1/2 boundary conditions and fail-fast invariants.
- `exp1_monte_carlo.py` & `exp1_monte_carlo_results.json` — Correlated-head Monte Carlo verification.
- `exp2_miscalibration_stress.py` & `exp2_miscalibration_results.json` — Heterogeneous miscalibration stress test.
- `exp3_real_datasets_amh_crc.py` & `exp3_real_datasets_results.json` — Real-world multi-head NLP benchmarks (`ContractNLI-Long` + `GoEmotions`).
- `PAPER.md` — Full paper with proofs of Lemma 1, Theorem 1, Theorem 2, and Proposition 1.
- `CITATION.cff` — Standard citation metadata (GitHub / Zenodo compatible).

## Citation

See [`CITATION.cff`](CITATION.cff) or use GitHub's **"Cite this repository"** button.
