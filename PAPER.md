# AMH-CRC: Finite-Sample Asymmetric Multi-Head Conformal Risk Control for Selective Abstention

**Author:** Carlo Maria Valla (Go Reply)  
**Version:** 1.1.0  
**Date:** December 28, 2026  
**Keywords:** Conformal Risk Control, Multi-Head Selective Classification, Asymmetric Cost-Sensitive Abstention, Finite-Sample Guarantees, PAC-RCPS, Family-Wise Risk, Multi-Label NLP, Formal Verification (Lean 4).

---

## Abstract

High-throughput document triage systems increasingly deploy shared-backbone multi-head classifiers that evaluate $Q$ simultaneous decisions per document (e.g., $Q=17$ legal contract obligations, $Q=5$ multi-axis LLM quality rubrics, or $Q=28$ multi-label semantic flags) and selectively abstain on uncertain heads by deferring them to expensive downstream models or human reviewers. Under asymmetric real-world error costs — where silently short-circuiting a critical class (such as a contract contradiction or severe defect) is orders of magnitude costlier than a benign error — existing post-hoc uncertainty frameworks fail along three axes: (i) **naive per-head conformal abstention** violates document-level risk bounds by up to $7.5\times$ under multiplicity; (ii) **exact finite-sample Bonferroni correction** ($\alpha / Q$) becomes **provably vacuous ($0\%$ coverage)** whenever calibration size $n_{\text{cal}} < Q B/\alpha - 1$; and (iii) **symmetric conformal baselines** (both prediction-set Joint Max-Score and direct Symmetric Family-Wise CRC) waste massive coverage on multi-class tasks ($K \ge 3$) by treating benign and critical errors identically.

We introduce **AMH-CRC** (*Asymmetric Multi-Head Conformal Risk Control*), a distribution-free post-hoc framework that couples **Elkan's (2001) Bayes asymmetric risk score** with **out-of-sample per-head miscalibration weights** $v_q > 0$ (estimated on a held-out auxiliary split $\mathcal{D}_{\text{aux}}$ never seen by gradient descent or calibration) inside a left-continuous, monotone family-wise document-level risk functional $L_{\text{FW}}(X, Y; \lambda) \in [0, B]$. We prove three finite-sample results: (**Theorem 1a**) under arbitrary unknown cross-head dependence across all $Q$ heads, AMH-CRC guarantees $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda})] \le \alpha$ via an exact single-sweep $O(n_{\text{cal}} Q \log(n_{\text{cal}} Q))$ algorithm returning the exact supremum $\hat{\lambda} \in [0, +\infty]$; (**Theorem 1b**) under continuous non-tied scores and finite $\hat{\lambda}$, AMH-CRC is non-conservative with tightness lower bound $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda})] \ge \alpha - \frac{2B}{n+1}$; and (**Theorem 2**) AMH-CRC remains **non-vacuous for all $n_{\text{cal}} \ge B/\alpha - 1$ — completely independent of $Q$**. We further derive a high-probability $(1 - \delta)$ **PAC-AMH-CRC** variant via exact Chernoff–KL RCPS inversion that remains non-vacuous even at $n_{\text{cal}} = 61, \alpha = 0.05, \delta = 0.05$, and mechanically verify the algebraic, rational left-continuity, finite-permutation exchangeability, and single-sweep equivalence core in **Lean 4.37.1** (`0 sorry`).

Across correlated Monte Carlo benchmarks ($Q \in \{5, 17, 50, 100\}$, 200 trials), heterogeneous miscalibration stress tests, and **three public multi-head NLP benchmarks** evaluated strictly on raw exchangeable softmax outputs over **500 random exchangeable cal/test re-splits** (**ContractNLI-Long** $Q=17, K=3$, 3 seeds; **HelpSteer2** $Q=5, K=5$, $n_{\text{test}}=4{,}000$; and **GoEmotions** $Q=28, K=2$, $n_{\text{test}}=5{,}427$), AMH-CRC strictly controls document-level asymmetric risk while delivering:
1. **`+31.42 pp` higher coverage** than Joint Max-Score Symmetric and **`+10.51 pp`** over single-change Symmetric FW-CRC (and **`+84.05 pp`** over vacuous Bonferroni) at $Q=100, n_{\text{cal}}=61$;
2. **`+36.97 pp` higher coverage (`35.13% → 72.10%`)** via Miscalibration-Weighted AMH-CRC under heterogeneous overconfidence ($Q=100, n_{\text{cal}}=500$);
3. **`42.03%` / `57.35%` coverage** on 3-seed **ContractNLI-Long** at $\alpha \in \{0.05, 0.10\}$ (**`+36.43–47.46 pp`** over Symmetric FW-CRC, **`+5.29 pp`** over Uniform AMH-CRC via out-of-sample $\mathcal{D}_{\text{aux}}$ weights, with `risk = 4.55% <= 5%` and `9.86% <= 10%`);
4. **`71.58%` / `93.87%` coverage** on large-scale 5-class **HelpSteer2** ($Q=5, K=5$) at $\alpha \in \{0.05, 0.10\}$ (**`+67.17–85.04 pp`** over Symmetric FW-CRC and **`+13.21–19.47 pp`** over non-vacuous Bonferroni Asymmetric CRC); and
5. **`+24.65 pp` higher coverage** than Bonferroni on **GoEmotions ($Q=28, K=2$)** at $\alpha = 0.05$, with **PAC-AMH-CRC ($1-\delta=0.95$)** keeping the **95th percentile** of test risk strictly below $\alpha$ across all three real datasets.

---

## 1. Introduction

In enterprise legal, LLM-guardrail, clinical, and safety triage, a single document $X$ must often be audited against $Q$ simultaneous criteria using a shared encoder with $Q$ classification heads. To reduce downstream LLM or expert review costs, each head $q \in \{1, \dots, Q\}$ may either **short-circuit (accept)** its non-critical prediction or **abstain (defer)** to an oracle. Two properties make this setting fundamentally harder than single-head selective classification [1, 2]:

1. **Multiplicity Across Correlated Heads:** Heads share the same document representation and exhibit strong cross-head statistical dependence. Controlling marginal error per head at level $\alpha$ causes the document-level probability of committing at least one critical leak to explode with $Q$.
2. **Extreme Cost Asymmetry:** Missing a critical class $c_q^*$ (e.g., a contract contradiction, a severe quality/safety defect, or a clinical pathology) carries cost $w_{\text{crit}} \gg w_{\text{benign}}$, where $w_{\text{benign}}$ is the cost of confusing two non-critical classes.

Prior work addresses pieces of this problem in isolation: **Elkan (2001)** [3] derives Bayes-optimal cost-sensitive decision thresholds for a single head assuming exact probabilities, with no finite-sample guarantee; **Conformal Risk Control (CRC)** [4] bounds expected monotonic losses in finite samples for a single scalar output; **Risk-Controlling Prediction Sets (RCPS)** [8] provides high-probability $(1-\delta)$ PAC risk control; **Selective Conformal Risk Control (SCRC)** [2] and **cost-sensitive human-in-the-loop conformal abstention** [9] handle asymmetric abstention for single-output decisions; and **tree-based multi-label conformal** [5] and **Hierarchical Group-Conditional CRC (HG-CRC)** [10] rely on Bonferroni corrections that become vacuous when $n_{\text{cal}}$ is modest relative to $Q$.

**Contributions.** We unify asymmetric decision theory and multi-head conformal risk control into **AMH-CRC**:
- We formalize **Family-Wise Asymmetric Document Risk** $L_{\text{FW}}(X, Y; \lambda) \in [0, B]$ and a **left-continuous, miscalibration-adapted Elkan-Bayes acceptance family** parameterized by a single scalar $\lambda \ge 0$, explicitly characterizing the $w_{\text{benign}} \le \alpha$ vs. $w_{\text{benign}} > \alpha$ regimes (Section 2).
- We prove **exact finite-sample risk control** (**Theorem 1a**), **tightness lower bound** (**Theorem 1b**), **Q-independent non-vacuity** (**Theorem 2**), and a **high-probability Chernoff–KL PAC-AMH-CRC** extension, backed by an exact single-sweep $O(n_{\text{cal}} Q \log(n_{\text{cal}} Q))$ algorithm and **Lean 4.37.1** machine-checked proofs (`0 sorry`) covering dense rational left-continuity, finite-permutation exchangeability, and single-sweep optimality (Section 3).
- We empirically validate AMH-CRC against **single-change ablation baselines** (`Symmetric FW-CRC`, `Bonferroni Asymmetric CRC`) across synthetic correlated-head suites and **three public multi-head NLP benchmarks** (`ContractNLI-Long`, `HelpSteer2`, `GoEmotions`) over **500 exchangeable re-splits** and asymmetry sweeps $R \in \{5, 10, 20, 50\}$ (Section 4).

---

## 2. Problem Formulation & AMH-CRC Methodology

Let $(X_1, Y_1), \dots, (X_n, Y_n), (X_{n+1}, Y_{n+1})$ be exchangeable document-level samples, where $Y_i = (Y_{i,1}, \dots, Y_{i,Q})$ has **arbitrary unknown joint dependence** across the $Q$ heads, and each head $q$ has label space $\mathcal{Y}_q = \{0, \dots, K_q - 1\}$ with a designated critical class $c_q^* \in \mathcal{Y}_q$.

A pre-trained multi-head classifier (fitted strictly on $\mathcal{D}_{\text{train}}^{\text{fit}}$, with zero parameter or temperature fitting on $\mathcal{D}_{\text{cal}}$) outputs raw class probabilities $\hat{p}_q(\cdot \mid X) \in \Delta^{K_q - 1}$ and top-1 prediction $\hat{y}_q(X) = \arg\max_{k} \hat{p}_q(k \mid X)$.

### 2.1 Elkan Bayes Asymmetric Risk Score
For any head $q$ with non-critical prediction $\hat{y}_q(X) \neq c_q^*$, the expected asymmetric selective loss under $\hat{p}_q$ is:
$$r_q(X) = \begin{cases} w_{\text{crit}}\,\hat{p}_q(c_q^* \mid X) + w_{\text{benign}}\,\big(1 - \hat{p}_q(\hat{y}_q(X) \mid X) - \hat{p}_q(c_q^* \mid X)\big), & \text{if } \hat{y}_q(X) \neq c_q^*, \\ +\infty, & \text{if } \hat{y}_q(X) = c_q^*, \end{cases}$$
where $w_{\text{crit}} = 1.0$ and $w_{\text{benign}} = 1/R$ (e.g., $R \in \{5, 10, 20, 50\}$). Setting $r_q(X) = +\infty$ when $\hat{y}_q(X) = c_q^*$ guarantees that predicted critical cases are **never** short-circuited (even when $\hat{\lambda} = +\infty$, since $+\infty < +\infty$ is false).

### 2.2 Out-of-Sample Miscalibration Weights & Left-Continuous Acceptance Policy
When a subset of heads is overconfident ($T_q < 1$), $r_q(X)$ underestimates their true risk, forcing a uniform global threshold $\lambda$ to over-tighten all other heads. Importantly, estimating miscalibration weights *in-sample* on training data memorized by an overparameterized neural network underestimates out-of-sample overconfidence. To obtain unbiased head weights **without breaking calibration/test exchangeability**, we carve a held-out auxiliary split $\mathcal{D}_{\text{aux}} \subset \mathcal{D}_{\text{train}}$ (never seen by gradient descent and disjoint from $\mathcal{D}_{\text{cal}} \cup \mathcal{D}_{\text{test}}$) and compute fixed weights $v_1, \dots, v_Q > 0$ (`fit_miscalibration_weights`):
$$v_q^{\text{miscal}} = \frac{\tilde{v}_q}{\frac{1}{Q}\sum_{j=1}^Q \tilde{v}_j}, \qquad \tilde{v}_q = \operatorname{clip}\!\left(\frac{\hat{\mathbb{P}}_{\text{aux}}(Y_q = c_q^* \mid \hat{y}_q \neq c_q^*) + \epsilon}{\hat{\mathbb{E}}_{\text{aux}}[\hat{p}_q(c_q^* \mid X) \mid \hat{y}_q \neq c_q^*] + \epsilon},\; 0.25,\; 20.0\right),$$
with $\epsilon = 10^{-3}$; heads with fewer than $10$ non-critical auxiliary predictions default to $\tilde{v}_q = 1.0$ (and $v_q^{\text{unif}} \equiv 1$ for Uniform AMH-CRC). We then define the **strict-inequality** single-parameter acceptance rule:
$$d_q(X; \lambda) = \mathbb{I}\!\big(v_q \cdot r_q(X) < \lambda\big) \in \{0, 1\}, \qquad \lambda \in [0, +\infty].$$

### 2.3 Family-Wise Asymmetric Document Loss & Benign-Error Regime
Given acceptance mask $d_q(X; \lambda)$, the per-head asymmetric selective loss is:
$$l_q(X, Y_q; \lambda) = d_q(X; \lambda) \cdot \Big[ w_{\text{crit}}\,\mathbb{I}(Y_q = c_q^*) + w_{\text{benign}}\,\mathbb{I}(Y_q \neq c_q^* \wedge \hat{y}_q(X) \neq Y_q) \Big] \in [0, B],$$
with $B = \max(w_{\text{crit}}, w_{\text{benign}}) = 1$. The **Family-Wise Asymmetric Document Loss** aggregates across all $Q$ heads via the maximum:
$$L_{\text{FW}}(X, Y; \lambda) = \max_{q \in \{1, \dots, Q\}} l_q(X, Y_q; \lambda) \in [0, B].$$

**Remark 1 (Benign-Error Constraint Regime: $w_{\text{benign}} \le \alpha$ vs. $w_{\text{benign}} > \alpha$).** Because $L_{\text{FW}}$ takes the maximum over heads rather than the sum, any document committing only benign errors (zero critical leaks) incurs $L_{\text{FW}} = w_{\text{benign}}$. Consequently, when $w_{\text{benign}} \le \alpha$ (e.g., $R = 50 \implies w_{\text{benign}} = 0.02 \le \alpha = 0.05$), the inequality $\mathbb{E}[L_{\text{FW}}] \le \alpha$ governs critical leaks directly while $w_{\text{benign}}$ acts through the ranking score $r_q(X)$ — it does **not** by itself cap benign error rate below $100\%$. Conversely, choosing $R < 1/\alpha$ (so $w_{\text{benign}} > \alpha$, e.g., $R \in \{5, 10\}$ at $\alpha = 0.05$) forces benign document errors to actively consume the CRC budget, tracing a smooth Pareto frontier between **Coverage** and **Selective Accuracy** (empirically mapped in Section 4.4 and Figure 2).

---

## 3. Theoretical Guarantees, PAC Extension & Formal Verification

**Lemma 1 (Left-Continuity, Monotonicity & Unconditional Zero Boundary).** *For every fixed document $(X, Y)$ and fixed weights $v_1, \dots, v_Q > 0$, the mapping $\lambda \mapsto L_{\text{FW}}(X, Y; \lambda)$ is **left-continuous**, monotonically non-decreasing on $[0, \infty]$, bounded in $[0, B]$, and satisfies $L_{\text{FW}}(X, Y; 0) = 0$ unconditionally (even if $r_q(X) = 0$ due to floating-point underflow).*

*Proof.* Because $v_q > 0$ and $r_q(X) \ge 0$, $v_q r_q(X) < 0$ is always false, hence $d_q(X; 0) = 0$ and $L_{\text{FW}}(X, Y; 0) = 0$. For $0 \le \lambda_1 \le \lambda_2$, $v_q r_q(X) < \lambda_1 \implies v_q r_q(X) < \lambda_2$, establishing monotonicity. For any increasing sequence $\lambda_m \uparrow \lambda$, $\mathbb{I}(s < \lambda_m) \to \mathbb{I}(s < \lambda)$ for every $s \in [0, \infty]$ (including $s = \lambda$, where both sides equal $0$), proving left-continuity of $d_q$, $l_q$, and $L_{\text{FW}} = \max_{q=1..Q} l_q$. $\square$

**Theorem 1a (Exact Finite-Sample AMH-CRC Risk Control).** *Let $\{(X_i, Y_i)\}_{i=1}^{n+1}$ be exchangeable document-level samples with arbitrary joint dependence across the $Q$ heads, and let $\hat{p}$ and $v_1, \dots, v_Q > 0$ be fixed independently of $\{(X_i, Y_i)\}_{i=1}^{n+1}$. For any target risk $\alpha \in (0, B)$, define:*
$$\hat{\lambda} = \sup \left\{ \lambda \ge 0 \;:\; \frac{1}{n + 1} \sum_{i=1}^{n} L_{\text{FW}}(X_i, Y_i; \lambda) + \frac{B}{n + 1} \le \alpha \right\},$$
*(with $\sup \emptyset = 0$, and $\hat{\lambda} = +\infty$ when the inequality holds for all $\lambda \ge 0$). Then:*
$$\mathbb{E}\!\Big[ L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda}) \Big] \le \alpha.$$

*Proof.* If $B/(n+1) > \alpha$, then $\hat{\lambda} = 0$ and $L_{\text{FW}}(X_{n+1}, Y_{n+1}; 0) = 0 \le \alpha$. Otherwise the feasible set contains $0$. Let $g(\lambda) = \frac{1}{n+1}\sum_{i=1}^{n+1} L_{\text{FW}}(X_i, Y_i; \lambda)$ and $\tilde{\lambda} = \sup\{\lambda \ge 0 : g(\lambda) \le \alpha\}$. By Lemma 1, $g$ is non-decreasing and **left-continuous**, so $g(\tilde{\lambda}) = \lim_{\lambda_m \uparrow \tilde{\lambda}} g(\lambda_m) \le \alpha$ (no upward jump at the supremum). Since $L_{\text{FW}}(X_{n+1}, Y_{n+1}; \lambda) \le B$, every $\lambda$ feasible for $\hat{\lambda}$ satisfies $g(\lambda) \le \alpha$, hence $\hat{\lambda} \le \tilde{\lambda}$ almost surely and $L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda}) \le L_{\text{FW}}(X_{n+1}, Y_{n+1}; \tilde{\lambda})$. Because $\tilde{\lambda}$ is a symmetric function of the exchangeable multiset $E = \{(X_i, Y_i)\}_{i=1}^{n+1}$, conditioning on $E$ gives $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \tilde{\lambda}) \mid E] = g(\tilde{\lambda}) \le \alpha$ [4]. Taking total expectation completes the proof. $\square$

**Theorem 1b (Tightness Lower Bound — Non-Conservativity).** *Suppose the scaled risks $\{v_q r_q(X_i)\}$ have continuous distributions (no ties almost surely), so at any threshold $\lambda$ at most one document $i \in \{1, \dots, n+1\}$ jumps in $L_{\text{FW}}(X_i, Y_i; \lambda)$ by at most $B$. If $\hat{\lambda} < +\infty$ almost surely, then:*
$$\mathbb{E}\!\Big[ L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda}) \Big] \ge \alpha - \frac{2B}{n + 1}.$$

*Proof.* Define the tight oracle $\check{\lambda} = \sup\{\lambda \ge 0 : \frac{1}{n+1}\sum_{i=1}^{n+1} L_{\text{FW}}(X_i, Y_i; \lambda) \le \alpha - \frac{B}{n+1}\}$. For any $\lambda$ feasible for $\check{\lambda}$, dropping the non-negative term $L_{\text{FW}}(X_{n+1}, Y_{n+1}; \lambda) \ge 0$ yields $\frac{1}{n+1}\sum_{i=1}^n L_{\text{FW}}(X_i, Y_i; \lambda) + \frac{B}{n+1} \le \alpha$, so $\check{\lambda} \le \hat{\lambda}$ almost surely. By monotonicity, $L_{\text{FW}}(X_{n+1}, Y_{n+1}; \hat{\lambda}) \ge L_{\text{FW}}(X_{n+1}, Y_{n+1}; \check{\lambda})$. Since $\check{\lambda} < +\infty$ is symmetric in $E$, for any $\epsilon > 0$, $g(\check{\lambda} + \epsilon) > \alpha - \frac{B}{n+1}$; under no ties, the right-limit jump at $\check{\lambda}$ is at most $\frac{B}{n+1}$, hence $g(\check{\lambda}) \ge \alpha - \frac{2B}{n+1}$. Conditioning on $E$ gives $\mathbb{E}[L_{\text{FW}}(X_{n+1}, Y_{n+1}; \check{\lambda}) \mid E] = g(\check{\lambda}) \ge \alpha - \frac{2B}{n+1}$. Taking total expectation completes the proof. $\square$

**Theorem 2 (Q-Independent Non-Vacuity vs. Bonferroni).** *Exact finite-sample Bonferroni Split Conformal (and Bonferroni Asymmetric CRC) at level $\alpha / Q$ requires $\lceil (n + 1)(1 - \alpha/Q) \rceil \le n$ (or $B/(n+1) \le \alpha/Q$), which fails — making Bonferroni strictly vacuous ($0\%$ coverage) — for every $n < \frac{Q B}{\alpha} - 1$. By contrast, let $\mathcal{S}_{\text{fin}} = \{(i, q) \in [n] \times [Q] : \hat{y}_q(X_i) \neq c_q^*\}$. Whenever $\mathcal{S}_{\text{fin}} \neq \emptyset$ with $s_{\min} = \min_{(i,q) \in \mathcal{S}_{\text{fin}}} v_q r_q(X_i) > 0$, AMH-CRC yields a strictly positive threshold $\hat{\lambda} \ge s_{\min} > 0$ for every $n \ge \frac{B}{\alpha} - 1$, completely independent of $Q$.*

*Proof.* Under strict `<` acceptance, every $\lambda \in [0, s_{\min}]$ accepts zero calibration pairs, so $\sum_{i=1}^n L_{\text{FW}}(X_i, Y_i; s_{\min}) = 0$. Whenever $n \ge B/\alpha - 1$, $\frac{0 + B}{n+1} \le \alpha$, so $s_{\min}$ is feasible and $\hat{\lambda} \ge s_{\min} > 0$. At $\alpha = 0.10, B = 1$, AMH-CRC is non-vacuous for $n \ge 9$ regardless of $Q$, whereas Bonferroni is vacuous for all $n < 169$ ($Q=17$) and all $n < 999$ ($Q=100$). $\square$

**Proposition 1 (Binary vs. Multi-Class Separation).** *For binary heads ($K_q = 2$, $c_q^* = 1$), whenever $\hat{y}_q(X) = 0 \neq c_q^*$ we have $1 - \hat{p}_q(0 \mid X) - \hat{p}_q(1 \mid X) = 0$, so $r_q(X) = w_{\text{crit}}\,\hat{p}_q(1 \mid X) = w_{\text{crit}}(1 - \hat{p}_q(0 \mid X))$ coincides with the symmetric score up to scale; AMH-CRC still dominates Bonferroni by Theorem 2. For multi-class heads ($K_q \ge 3$), $r_q(X)$ strictly separates critical probability $\hat{p}_q(c_q^* \mid X)$ from benign ambiguity $1 - \hat{p}_q(\hat{y}_q \mid X) - \hat{p}_q(c_q^* \mid X)$, allowing AMH-CRC to dominate **both** Bonferroni and Symmetric FW-CRC.*

**Corollary 1 (High-Probability PAC-AMH-CRC via Exact Chernoff–KL RCPS).** *When $\{(X_i, Y_i)\}_{i=1}^n$ are i.i.d. and $Z_i(\lambda) = L_{\text{FW}}(X_i, Y_i; \lambda) / B \in [0, 1]$, convexity of $z \mapsto e^{tz}$ on $[0, 1]$ gives $\mathbb{E}[e^{t Z_i(\lambda)}] \le 1 - \mu(\lambda) + \mu(\lambda) e^t$, matching the Bernoulli MGF. By monotone RCPS [8], setting $\hat{\lambda}_{\text{PAC}} = \sup\{\lambda \ge 0 : \frac{1}{n}\sum_{i=1}^n Z_i(\lambda) \le p_{\max}(\alpha/B, n, \delta)\}$ where $p_{\max}(q, n, \delta) = \sup\{p \in [0, q] : n \cdot D_{\text{KL}}(\text{Bern}(p) \| \text{Bern}(q)) \ge \ln(1/\delta)\}$ guarantees:*
$$\mathbb{P}_{\mathcal{D}_{\text{cal}}}\!\Big(\mathbb{E}[L_{\text{FW}}(X_{\text{test}}, Y_{\text{test}}; \hat{\lambda}_{\text{PAC}}) \mid \mathcal{D}_{\text{cal}}] \le \alpha\Big) \ge 1 - \delta.$$
*Unlike Hoeffding's bound (which is vacuous at $n_{\text{cal}}=61, \alpha=0.05, \delta=0.05$), Chernoff–KL PAC-AMH-CRC is non-vacuous whenever $(1 - \alpha/B)^n \le \delta$ (e.g., $0.95^{61} = 0.0437 < 0.05$).*

**Exact Single-Sweep $O(n Q \log(n Q))$ Calibration (`calibrate_amh_crc`).** Sorting the finite breakpoints $\mathcal{S}_{\text{fin}}$ ascending and sweeping once with an $O(n)$ per-document maximum array `doc_state` returns the exact supremum $\hat{\lambda} \in [0, +\infty]$ (returning exact `np.inf` if all finite calibration pairs stay within budget) with zero grid-discretization error.

**Machine-Checked Formal Verification (Lean 4.37.1, `0 sorry`).** In `formal/AmhCrcProofs.lean` (`lean formal/AmhCrcProofs.lean`, zero external dependencies, `0` warnings, `0 sorry`), we mechanically verify:
1. **Lemma 1** (`lemma1_zero_boundary`, `lemma1_monotone`, `lemma1_bounded`);
2. **Dense Rational Left-Continuity on $\mathbb{Q}_{\ge 0}$** (`RatScore`, `rat_strict_lt_zero_false`, `rat_left_continuous_open`, `rat_left_continuous_closed`);
3. **Theorem 1 Deterministic Core & Finite-Permutation Exchangeability** (`theorem1_empirical_implies_oracle`, `theorem1_monotone_domination`, `totalLoss_perm` over `List.Perm`, `theorem1_exchangeable_multiset_bound`);
4. **Single-Sweep Calibration Soundness & Optimality** (`totalLoss_constant_on_gap`, `sweepBreakpoints_sound`, `sweepBreakpoints_optimal`);
5. **Theorem 2 & Proposition 1** (`theorem2_amh_nonvacuous`, `theorem2_bonferroni_vacuous_contractnli_q17`, `theorem2_bonferroni_vacuous_q100_n500`, `proposition1_binary_reduction`).

---

## 4. Empirical Validation

All scripts, unit tests (`9/9 pytest`), Lean 4 proofs, figure generators, and raw JSON artifacts (`amh_crc_core.py`, `exp1_monte_carlo.py`, `exp2_miscalibration_stress.py`, `exp3_real_datasets_amh_crc.py`, `exp4_helpsteer2_amh_crc.py`, `generate_figures.py`, MIT license at `https://github.com/cmvalla/amh-crc`) are 100% self-contained. Unless stated otherwise, $w_{\text{crit}} = 1.0, w_{\text{benign}} = 0.02$ ($R = 50$).

To eliminate confounded comparisons, we include two **single-change ablation baselines** alongside standard conformal baselines:
- **`Symmetric FW-CRC`:** identical direct selective FW-CRC algorithm, but with symmetric costs $w_{\text{crit}} = w_{\text{benign}} = 1.0$ (isolates the gain of Elkan asymmetric scoring).
- **`Bonferroni Asym-CRC`:** identical Elkan asymmetric risk score, but calibrated per-head at Bonferroni level $\alpha / Q$ (isolates the gain of Joint FW aggregation vs. Bonferroni).

### 4.1 Experiment 1: Correlated Multi-Head Monte Carlo Verification ($Q \in \{5, 17, 50, 100\}$)
$200$ Monte Carlo trials per $(Q, n_{\text{cal}})$ pair ($n_{\text{train}}=400, n_{\text{test}}=300$, 3-class with 12% critical prevalence, latent document correlation $\rho = 0.4$, 70% easy heads $\sigma=0.35$ / 30% hard heads $\sigma=1.45$, target $\alpha = 10\%$):

| $(Q, n_{\text{cal}})$ | **Naive Per-Head** *(Risk / Cov)* | **Bonf. Exact** *(Risk / Cov)* | **Bonf. Asym-CRC** *(Risk / Cov)* | **Joint Max-Score Sym.** *(Risk / Cov)* | **Symmetric FW-CRC** *(Risk / Cov)* | **AMH-CRC Weighted (Ours)** *(Risk / Cov)* |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $(5, 61)$ | `1.48%` / `80.23%` | `0.33%` / `73.71%` | `1.71%` / `85.33%` | `0.92%` / `81.95%` | `1.90%` / `85.95%` | **`2.26%`** / **`86.95%`** |
| $(17, 61)$ | `4.46%` / `80.36%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.78%` / `76.76%` | `2.37%` / `82.16%` | **`6.43%`** / **`86.86%`** |
| $(17, 150)$ | `4.85%` / `80.28%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.83%` / `78.02%` | `2.44%` / `82.48%` | **`6.66%`** / **`86.93%`** |
| $(50, 61)$ | **`10.42%`** *(viol.)* / `80.37%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.64%` / `69.15%` | `2.51%` / `79.58%` | **`8.45%`** / **`85.54%`** |
| $(50, 150)$ | **`11.68%`** *(viol.)* / `80.20%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.69%` / `72.97%` | `2.43%` / `79.94%` | **`9.84%`** / **`86.04%`** |
| $(100, 61)$ | **`19.18%`** *(viol.)* / `80.31%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.57%` / `52.63%` | `2.29%` / `73.54%` | **`9.25%`** / **`84.05%`** |
| $(100, 500)$ | **`23.01%`** *(viol.)* / `80.22%` | `0.00%` / **`0.00%`** | `0.00%` / **`0.00%`** | `0.68%` / `62.77%` | `2.35%` / `75.88%` | **`10.00%`** / **`84.52%`** |

### 4.2 Experiment 2: Heterogeneous Per-Head Miscalibration Stress Test
Introducing heterogeneous overconfidence ($T_q = 0.30$ on 30% noisy heads, $T_q = 1.0$ on 70% clean heads; $200$ trials, $\alpha=10\%$, `mean ± std`):

| $(Q, n_{\text{cal}})$ | **AMH-CRC Uniform** *(Risk / Cov)* | **AMH-CRC Miscal-Weighted** *(Risk / Cov)* | **Coverage Gain** |
| :---: | :---: | :---: | :---: |
| $(17, 61)$ | `6.16±1.65%` / `86.72±1.61%` | `6.18±1.62%` / `86.86±0.63%` | `+0.14 pp` |
| $(50, 61)$ | `8.81±3.63%` / `70.89±22.91%` | **`8.80±3.62%`** / **`80.06±15.50%`** | **`+9.17 pp`** |
| $(100, 61)$ | `8.93±4.00%` / `37.41±22.22%` | **`8.73±4.00%`** / **`54.38±26.82%`** | **`+16.97 pp`** |
| $(100, 500)$ | `9.96±2.12%` / `35.13±12.76%` | **`9.83±2.08%`** / **`72.10±12.70%`** | **`+36.97 pp` ($2.05\times$)** |

![Scaling with Q and Heterogeneous Overconfidence Stress Test](figures/fig3_miscalibration_scaling.svg)

### 4.3 Experiment 3: Real-World Multi-Head NLP Benchmarks (500 Exchangeable Re-Splits)

All three real benchmarks use a shared `jhu-clsp/mmBERT-small` multi-head encoder with **zero calibration-set temperature fitting** (strictly exchangeable raw softmax) and a held-out auxiliary split $\mathcal{D}_{\text{aux}} \subset \mathcal{D}_{\text{train}}$ (never seen by gradient descent) to estimate unbiased $v_q^{\text{miscal}}$:
1. **ContractNLI-Long** [6]: $Q=17$ 3-class legal obligation heads (`critical = contradiction`), **3 seeds (`42, 1337, 2026`)**, `train_fit=360 / aux=63`, `500` exchangeable re-splits of `cal=61 / test=123` (`1,500` total splits, $L=1024$).
2. **HelpSteer2** [11]: $Q=5$ dense **5-class** LLM response quality heads (`helpfulness, correctness, coherence, complexity, verbosity`; `critical = score 0`), `train_fit=8,000 / aux=1,500`, `500` exchangeable re-splits of `cal=1,000 / test=4,000` ($L=256$).
3. **GoEmotions (simplified)** [7]: $Q=28$ **binary** emotion heads (`critical = present`), `train_fit=6,800 / aux=1,200`, `500` exchangeable re-splits of `cal=1,000 / test=5,427` ($L=128$).

#### Table 4.3A: ContractNLI-Long ($Q=17, K=3$, 3 Seeds $\times$ 500 Exchangeable Re-Splits, $n_{\text{cal}}=61, n_{\text{test}}=123$)
| Target $\alpha$ | Method | FW Asym. Risk *(p95)* | Doc Crit. Leak | Per-Head Coverage | Selective Acc. |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **$\alpha = 0.05$** | Naive Per-Head Conformal | `2.85±0.27%` *(7.20%)* | `2.35%` | `22.23±0.76%` | `91.62%` |
| | Exact Bonferroni ($\alpha / 17$) | `0.00%` *(0.00%)* | `0.00%` | **`0.00%`** *(vacuous)* | `100.00%` |
| | Bonferroni Asym-CRC *(1-change)* | `0.00%` *(0.00%)* | `0.00%` | **`0.00%`** *(vacuous)* | `100.00%` |
| | Joint Max-Score (Symmetric) | `0.00%` *(0.01%)* | `0.00%` | `0.10±0.08%` | `99.05%` |
| | Symmetric FW-CRC *(1-change)* | `1.35±1.11%` *(3.68%)* | `1.28%` | `5.60±0.24%` | `95.25%` |
| | **AMH-CRC Uniform (Ours)** | **`4.56±0.48%`** *(9.68%)* | `3.35%` | `36.74±11.18%` | `83.71%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`4.55±0.42%`** *(9.78%)* | `3.01%` | **`42.03±4.30%`** *(+36.43 pp vs SymCRC)* | `79.46%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`0.06±0.00%`** *(**0.16% ≤ 5%**)* | **`0.00%`** | `5.03±0.15%` | `96.95%` |
| **$\alpha = 0.10$** | Naive Per-Head Conformal | **`11.56±1.25%`** *(violates!)* | `10.51%` | `41.56±0.58%` | `86.18%` |
| | Bonferroni Exact / Asym-CRC | `0.00%` *(0.00%)* | `0.00%` | **`0.00%`** *(vacuous)* | `100.00%` |
| | Joint Max-Score (Symmetric) | `0.18±0.15%` *(1.42%)* | `0.17%` | `0.94±0.62%` | `97.91%` |
| | Symmetric FW-CRC *(1-change)* | `3.11±1.28%` *(6.20%)* | `2.98%` | `9.89±0.98%` | `94.25%` |
| | **AMH-CRC Uniform (Ours)** | **`9.66±0.15%`** *(17.58%)* | `8.11%` | `55.57±6.49%` | `79.55%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`9.86±0.22%`** *(18.10%)* | `8.21%` | **`57.35±3.71%`** *(+47.46 pp vs SymCRC)* | `77.84%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`2.94±0.25%`** *(**7.35% ≤ 10%**)* | **`1.63%`** | **`34.48±6.37%`** | `82.23%` |
| **$\alpha = 0.15$** | Naive Per-Head Conformal | **`18.25±1.10%`** *(violates!)* | `16.96%` | `55.58±0.24%` | `82.86%` |
| | Symmetric FW-CRC *(1-change)* | `4.56±1.22%` *(6.86%)* | `4.36%` | `13.78±1.76%` | `93.51%` |
| | **AMH-CRC Uniform (Ours)** | **`14.62±0.23%`** *(23.70%)* | `13.01%` | **`68.50±1.42%`** | `77.68%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`14.64±0.12%`** *(23.71%)* | `13.02%` | **`67.57±0.27%`** | `77.59%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`6.50±0.13%`** *(**13.25% ≤ 15%**)* | **`4.87%`** | **`48.85±5.61%`** | `78.16%` |

*Key insight:* Moving $v_q^{\text{miscal}}$ estimation from in-sample memorized training data to held-out $\mathcal{D}_{\text{aux}}$ unlocks a **`+5.29 pp` coverage gain** over Uniform AMH-CRC at $\alpha=0.05$ (`36.74% → 42.03%`) while cutting cross-seed coverage variance by **$2.6\times$** (`11.18% → 4.30%`). Across all 3 $\alpha$ levels, Theorem 1a holds in expectation (`4.55% ≤ 5%`, `9.86% ≤ 10%`, `14.64% ≤ 15%`), and **PAC-AMH-CRC** keeps even the **95th-percentile** tail risk strictly below $\alpha$.

#### Table 4.3B: HelpSteer2 ($Q=5, K=5$, Large-Scale Multi-Class, 500 Exchangeable Re-Splits, $n_{\text{cal}}=1{,}000, n_{\text{test}}=4{,}000$)
| Target $\alpha$ | Method | FW Asym. Risk *(p95)* | Doc Crit. Leak | Per-Head Coverage | Selective Acc. |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **$\alpha = 0.05$** | Exact Bonferroni ($\alpha / 5$) | `0.02±0.01%` *(0.03%)* | `0.02%` | `0.02%` | `80.96%` |
| | Joint Max-Score (Symmetric) | `0.02±0.01%` *(0.03%)* | `0.02%` | `0.03%` | `74.40%` |
| | Symmetric FW-CRC *(1-change)* | `0.33±0.08%` *(0.44%)* | `0.24%` | `4.41%` | `76.67%` |
| | Bonferroni Asym-CRC *(1-change)* | `3.04±0.41%` *(3.71%)* | `1.89%` | `58.37%` | `65.74%` |
| | **AMH-CRC Uniform (Ours)** | **`4.92±0.60%`** *(5.96%)* | `3.60%` | `71.14%` | `63.64%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`4.92±0.60%`** *(5.91%)* | `3.61%` | **`71.58%`** *(+67.17 pp vs SymCRC)* | `63.39%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`3.43±0.46%`** *(**4.27% ≤ 5%**)* | **`2.20%`** | **`61.16%`** | `65.57%` |
| **$\alpha = 0.10$** | Symmetric FW-CRC *(1-change)* | `0.61±0.09%` *(0.77%)* | `0.42%` | `8.83%` | `76.29%` |
| | Bonferroni Asym-CRC *(1-change)* | `5.61±0.69%` *(6.81%)* | `4.26%` | `74.40%` | `62.76%` |
| | **AMH-CRC Uniform (Ours)** | `10.06±0.99%` *(11.75%)* | `8.59%` | `93.71%` | `58.28%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | `10.06±0.98%` *(11.72%)* | `8.59%` | **`93.87%`** *(+85.04 pp vs SymCRC)* | `58.18%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`7.88±0.83%`** *(**9.30% ≤ 10%**)* | **`6.45%`** | **`85.87%`** | `59.90%` |

*(At $\alpha = 0.15$, `AMH-CRC Miscal-Weighted` saturates at `99.34%` coverage with `12.84% <= 15%` risk vs. `13.17%` for Symmetric FW-CRC and `83.55%` for Bonferroni Asym-CRC; `PAC-AMH-CRC` achieves `98.34%` coverage with `p95 risk = 13.19% <= 15%`. At $\alpha = 0.10$, the 500-split mean `10.06%` is within $0.06$ pp of $10.00\%$ — inside $1.4\times$ Monte Carlo SE $= 0.98\%/\sqrt{500} = 0.044\%$ — and matches Theorem 1b's tightness lower bound $\alpha - 2/(1001) = 9.80\%$.)*

![Empirical FW Risk and Per-Head Coverage across Target Alpha](figures/fig1_risk_coverage_alpha.svg)

#### Table 4.3C: GoEmotions ($Q=28, K=2$, Binary Multi-Label, 500 Exchangeable Re-Splits, $n_{\text{cal}}=1{,}000, n_{\text{test}}=5{,}427$)
| Target $\alpha$ | Method | FW Asym. Risk *(p95)* | Per-Head Coverage | Selective Acc. |
| :---: | :--- | :---: | :---: | :---: |
| **$\alpha = 0.05$** | Naive Per-Head Conformal | **`37.69±0.83%`** *(7.5$\times$ viol.!)* | `93.45%` | `98.38%` |
| | Exact Bonferroni ($\alpha / 28$) | `2.66±0.51%` *(3.54%)* | `38.79%` | `99.75%` |
| | Bonferroni Asym-CRC *(1-change)* | `2.71±0.52%` *(3.65%)* | `38.99%` | `99.75%` |
| | Symmetric FW-CRC *(1-change)* | `4.98±0.72%` *(6.32%)* | `62.61%` | `99.71%` |
| | **AMH-CRC Uniform (Ours)** | **`4.98±0.72%`** *(6.32%)* | `62.61%` | `99.71%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`4.99±0.73%`** *(6.19%)* | **`63.44%`** *(+24.65 pp vs Bonf)* | **`99.71%`** |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`3.49±0.61%`** *(**4.55% ≤ 5%**)* | **`54.29%`** | **`99.77%`** |
| **$\alpha = 0.10$** | Naive Per-Head Conformal | **`30.68±0.65%`** *(3.1$\times$ viol.!)* | `89.29%` | `98.67%` |
| | Exact Bonferroni ($\alpha / 28$) | `5.15±0.73%` *(6.41%)* | `58.26%` | `99.68%` |
| | Bonferroni Asym-CRC *(1-change)* | `7.76±0.89%` *(9.29%)* | `68.60%` | `99.59%` |
| | Symmetric FW-CRC / AMH-CRC Uniform | **`9.95±1.05%`** *(11.87%)* | `77.30%` | `99.52%` |
| | **AMH-CRC Miscal-Weighted (Ours)** | **`9.97±1.03%`** *(11.72%)* | **`77.74%`** *(+19.48 pp vs Bonf)* | `99.52%` |
| | **PAC-AMH-CRC ($1-\delta=0.95$)** | **`7.77±0.95%`** *(**9.31% ≤ 10%**)* | **`72.89%`** | **`99.61%`** |

As predicted by **Proposition 1**, on binary `GoEmotions` ($K=2$), `AMH-CRC Uniform` coincides **identically** with `Symmetric FW-CRC` (`4.98% / 62.61%`, `9.95% / 77.30%`), while `AMH-CRC Miscal-Weighted` gains additional coverage (`+0.83 pp` over Uniform, `+24.65 pp` over Bonferroni) right against Theorem 1b's tightness bound (`4.99%` vs. `5.00%`, `9.97%` vs. `10.00%`).

### 4.4 Experiment 4: Asymmetry Cost Ratio Ablation ($R \in \{5, 10, 20, 50\}$ at $\alpha = 0.05$)

Sweeping $R = w_{\text{crit}} / w_{\text{benign}}$ across both multi-class benchmarks empirically validates **Remark 1**:

| Cost Ratio $R$ ($w_{\text{benign}}$) | Regime at $\alpha = 0.05$ | **ContractNLI-Long** *(Risk / Cov / Sel. Acc. / Crit. Leak)* | **HelpSteer2** *(Risk / Cov / Sel. Acc. / Crit. Leak)* |
| :---: | :---: | :---: | :---: |
| **$R = 5$ (`0.20`)** | $w_{\text{benign}} > \alpha$ *(benign constrained)* | `3.65%` / `13.38%` / **`92.92%`** / **`0.59%`** | `4.91%` / `19.50%` / **`74.57%`** / **`0.16%`** |
| **$R = 10$ (`0.10`)** | $w_{\text{benign}} > \alpha$ *(benign constrained)* | `3.64%` / `20.14%` / **`90.10%`** / `0.68%` | `4.87%` / `35.65%` / **`71.21%`** / `0.66%` |
| **$R = 20$ (`0.05`)** | $w_{\text{benign}} = \alpha$ *(boundary)* | `3.86%` / `30.12%` / `85.52%` / `1.15%` | `4.95%` / `58.38%` / `66.29%` / `1.96%` |
| **$R = 50$ (`0.02`)** | $w_{\text{benign}} < \alpha$ *(critical-dominated)* | `4.26%` / **`41.35%`** / `79.58%` / `2.73%` | `4.91%` / **`71.48%`** / `63.42%` / `3.59%` |

![Asymmetry Ratio R Ablation](figures/fig2_asymmetry_ablation_R.svg)

Practitioners can directly dial $R$ to trade **Selective Accuracy** (`92.92%` at $R=5$ on ContractNLI-Long) against **Coverage** (`41.35%` at $R=50$) while maintaining strict finite-sample risk control (`<= 5%`) everywhere.

---

## 5. Honest Limitations & Future Work

1. **Exchangeability Assumption:** Like all split-conformal risk control and RCPS methods, AMH-CRC and PAC-AMH-CRC assume exchangeability (or i.i.d. draws for PAC) between $\mathcal{D}_{\text{cal}}$ and $\mathcal{D}_{\text{test}}$; under covariate or label shift, importance-weighted conformal risk control or periodic recalibration is required.
2. **Benign-Error Trade-Off at Large $R$:** As analyzed in Remark 1 and Section 4.4, choosing $w_{\text{benign}} < \alpha$ maximizes coverage by focusing the CRC budget on critical leaks, at the expense of lower selective accuracy on benign confusions (`79.5%` on ContractNLI-Long, `63.4%` on 5-class HelpSteer2). Applications requiring tight benign-error caps should operate in the $w_{\text{benign}} > \alpha$ regime ($R \in \{5, 10\}$) or pair AMH-CRC with an explicit secondary benign-error constraint.
3. **Auxiliary Split Budget for $v_q^{\text{miscal}}$:** Estimating unbiased out-of-sample miscalibration weights requires carving a held-out $\mathcal{D}_{\text{aux}} \subset \mathcal{D}_{\text{train}}$ (or $K$-fold cross-fitting on $\mathcal{D}_{\text{train}}$), which slightly reduces the training set size when data is scarce.

---

## 6. Conclusion

**AMH-CRC** unifies Elkan's asymmetric decision theory with finite-sample multi-head conformal risk control. Optimizing a single scalar threshold over out-of-sample miscalibration-weighted Elkan risk scores under a left-continuous family-wise bounded loss guarantees exact finite-sample risk control (**Theorem 1a**), non-conservative tightness (**Theorem 1b**), and $Q$-independent non-vacuity (**Theorem 2**), alongside a non-vacuous high-probability **Chernoff–KL PAC-AMH-CRC** extension and machine-checked **Lean 4** proofs (`0 sorry`). Across three real multi-head NLP benchmarks and 500 exchangeable re-splits, AMH-CRC outperforms single-change `Symmetric FW-CRC` by **`+36.4–85.0 pp`** on multi-class tasks (`ContractNLI-Long`, `HelpSteer2`) and Bonferroni by **`+24.7 pp`** on high-$Q$ binary tasks (`GoEmotions`).

---

## References

1. **Y. Geifman and R. El-Yaniv (2017).** *"Selective Classification for Deep Neural Networks"*, Advances in Neural Information Processing Systems (NeurIPS 2017).
2. **Y. Xu, W. Guo, and Z. Wei (2025).** *"Selective Conformal Risk Control"*, arXiv:2512.12844.
3. **C. Elkan (2001).** *"The Foundations of Cost-Sensitive Learning"*, Proceedings of IJCAI 2001, pp. 973–978.
4. **A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster (2024).** *"Conformal Risk Control"*, Proceedings of ICLR 2024 (arXiv:2208.02814).
5. **C. Tyagi and W. Guo (2023).** *"Multi-label Classification under Uncertainty: A Tree-based Conformal Prediction Approach"*, Proceedings of the Twelfth Symposium on Conformal and Probabilistic Prediction with Applications (COPA 2023), PMLR Vol. 204.
6. **Y. Koreeda and C. D. Manning (2021).** *"ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts"*, Findings of EMNLP 2021 (arXiv:2110.01799).
7. **D. Demszky, D. Movshovitz-Attias, J. Ko, A. Cowen, G. Nemade, and S. Ravi (2020).** *"GoEmotions: A Dataset of Fine-Grained Emotions"*, Proceedings of ACL 2020 (arXiv:2005.00547).
8. **S. Bates, A. Angelopoulos, L. Lei, J. Malik, and M. I. Jordan (2021).** *"Distribution-Free, Risk-Controlling Prediction Sets"*, Journal of the ACM (arXiv:2101.02703).
9. **M. Singh, A. Srikantha, and S. Lakhanpal (2026).** *"Cost-Sensitive Conformal Prediction and Human-in-the-Loop Abstention for Imbalanced High-Stakes Decision Support: A Multi-Domain Benchmark"*, arXiv:2607.27143.
10. **M. Salem, D. Pontes, L. Böhm, and A. Ferrugem (2026).** *"Hierarchical Group-Conditional Conformal Risk Control for Selective Prediction in Language Models"*, arXiv:2607.24562.
11. **Z. Wang, Y. Dong, O. Delalleau, J. Zeng, G. Shen, D. Egert, J. J. Zhang, M. N. Sreedhar, and O. Kuchaiev (2024).** *"HelpSteer2: Open-source dataset for training top-performing reward models"*, Advances in Neural Information Processing Systems (NeurIPS 2024, arXiv:2406.08673).
