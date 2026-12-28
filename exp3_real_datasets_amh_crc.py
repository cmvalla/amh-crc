#!/usr/bin/env python3
"""
Experiment 3 (Real Multi-Head NLP Benchmarks for AMH-CRC v1.1.0):
  Benchmark A: ContractNLI-Long (Q=17 legal obligation heads, 3-class, n_cal=61, n_test=123, L=1024)
               - 3 seeds (42, 1337, 2026)
               - Held-out auxiliary split D_aux (15% of train, never seen by gradient descent) for v_q^miscal
               - 500 exchangeable random cal/test re-splits per seed
               - Asymmetry cost ratio ablation R in {5, 10, 20, 50} at alpha = 0.05
  Benchmark B: GoEmotions (Google Research, Q=28 correlated binary heads, n_cal=1000, n_test=5427)
               - Held-out auxiliary split D_aux (1,200 samples) + 500 exchangeable cal/test re-splits

Compares 9 methods across alpha in {0.05, 0.10, 0.15}:
  1. Naive Per-Head Split Conformal (symmetric)
  2. Exact Finite-Sample Bonferroni Conformal (alpha / Q, symmetric)
  3. Bonferroni Asymmetric CRC (alpha / Q, Elkan score — 1-change ablation)
  4. Joint Max-Score Conformal (symmetric)
  5. Symmetric FW-CRC (direct selective FW-CRC, w_crit=w_benign=1 — 1-change ablation)
  6. Pure Uncontrolled Elkan (2001) (R=50)
  7. FW-AMH-CRC Uniform (Ours, v_q = 1)
  8. FW-AMH-CRC Miscalibration-Weighted (Ours, out-of-sample D_aux v_q)
  9. PAC-AMH-CRC (Ours, high-probability 1 - delta = 0.95 via Chernoff-KL RCPS)

License: MIT (c) 2026 Carlo Maria Valla
"""
from __future__ import annotations

import json
import random
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from amh_crc_core import (
    accept_amh_crc,
    accept_bonferroni_asym_crc,
    accept_symmetric_fw_crc,
    calibrate_amh_crc,
    calibrate_bonferroni_asym_crc,
    calibrate_pac_amh_crc,
    calibrate_symmetric_fw_crc,
    compute_elkan_risk_scores,
    evaluate_acceptance_rule,
    fit_miscalibration_weights,
)

MODEL_NAME = "jhu-clsp/mmBERT-small"
NUM_HEADS = 17
CACHE_DIR = Path("logits_cache")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def make_collate(pad_id: int):
    pid = int(pad_id if pad_id is not None else 0)

    def fn(batch):
        m = ((max(len(x["input_ids"]) for x in batch) + 7) // 8) * 8
        return {
            "input_ids": torch.tensor([x["input_ids"] + [pid] * (m - len(x["input_ids"])) for x in batch], dtype=torch.long),
            "attention_mask": torch.tensor([x["attention_mask"] + [0] * (m - len(x["attention_mask"])) for x in batch], dtype=torch.long),
            "y": torch.tensor([x["y"] for x in batch], dtype=torch.long),
        }

    return fn


def load_contractnli_long() -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    zip_path = hf_hub_download("kiddothe2b/contract-nli", "contract_nli_long.zip", repo_type="dataset")
    label_map = {"neutral": 0, "entailment": 1, "contradiction": 2}
    with zipfile.ZipFile(zip_path) as z:
        rows = [json.loads(line) for line in z.read("contract_nli_long.jsonl").decode("utf-8").splitlines()]
    hyps = sorted({item["hypothesis"] for item in rows[0]["hypothesises/labels"]})
    assert len(hyps) == NUM_HEADS
    hyp_to_idx = {h: i for i, h in enumerate(hyps)}
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for r in rows:
        y = [0] * NUM_HEADS
        for item in r["hypothesises/labels"]:
            y[hyp_to_idx[item["hypothesis"]]] = label_map[item["label"].lower()]
        splits[r["subset"]].append({"text": r["premise"], "y": y})
    return splits, hyps


class FullDocDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok: Any, max_len: int):
        self.ids, self.mask, self.y = [], [], []
        for r in rows:
            enc = tok(r["text"], truncation=True, max_length=max_len)
            self.ids.append(enc["input_ids"])
            self.mask.append(enc["attention_mask"])
            self.y.append(r["y"])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i], "y": self.y[i]}


class MultiHeadClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_heads: int, num_classes: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        h = self.encoder.config.hidden_size
        self.heads = nn.ModuleList([nn.Linear(h, num_classes) for _ in range(num_heads)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mp = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.stack([head(mp) for head in self.heads], dim=1)


def evaluate_all_methods(
    aux_probs: np.ndarray,
    aux_y: np.ndarray,
    ca_probs: np.ndarray,
    ca_y: np.ndarray,
    te_probs: np.ndarray,
    te_y: np.ndarray,
    critical_class: int,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15),
    w_crit: float = 1.0,
    w_benign: float = 0.02,
    pac_delta: float = 0.05,
    in_sample_probs: np.ndarray | None = None,
    in_sample_y: np.ndarray | None = None,
) -> Dict[str, Any]:
    n_cal, Q, _ = ca_probs.shape
    n_test = te_probs.shape[0]
    ca_s = 1.0 - ca_probs[np.arange(n_cal)[:, None], np.arange(Q)[None, :], ca_y]
    te_preds, _ = compute_elkan_risk_scores(te_probs, critical_class, w_crit, w_benign)
    v_u = np.ones(Q, dtype=np.float64)
    v_aux = fit_miscalibration_weights(aux_probs, aux_y, critical_class)
    v_ins = fit_miscalibration_weights(in_sample_probs, in_sample_y, critical_class) if in_sample_probs is not None else None

    out: Dict[str, Any] = {}
    for alpha in alphas:
        res_a: Dict[str, Any] = {}

        # 1) Naive Per-Head Split Conformal
        q_lvl = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_naive = np.array([np.quantile(ca_s[:, q], q_lvl, method="higher") for q in range(Q)])
        sets_naive = (1.0 - te_probs) <= q_naive[None, :, None]
        m_naive = (sets_naive.sum(axis=2) == 1) & (~sets_naive[:, :, critical_class])
        res_a["naive_per_head"] = evaluate_acceptance_rule(m_naive, te_probs, te_y, critical_class, w_crit, w_benign)

        # 2) Exact Finite-Sample Bonferroni (symmetric)
        k_bonf = int(np.ceil((n_cal + 1) * (1.0 - alpha / Q)))
        if k_bonf > n_cal:
            m_bonf = np.zeros((n_test, Q), dtype=bool)
            bonf_vacuous = True
        else:
            bonf_vacuous = False
            q_bonf = np.array([np.quantile(ca_s[:, q], k_bonf / n_cal, method="higher") for q in range(Q)])
            sets_bonf = (1.0 - te_probs) <= q_bonf[None, :, None]
            m_bonf = (sets_bonf.sum(axis=2) == 1) & (~sets_bonf[:, :, critical_class])
        res_a["bonferroni_exact"] = {
            **evaluate_acceptance_rule(m_bonf, te_probs, te_y, critical_class, w_crit, w_benign),
            "vacuous": bonf_vacuous,
        }

        # 3) Bonferroni Asymmetric CRC (1-change ablation: Elkan score + Bonferroni alpha/Q)
        lams_ba = calibrate_bonferroni_asym_crc(ca_probs, ca_y, alpha, critical_class, w_crit, w_benign)
        m_ba = accept_bonferroni_asym_crc(te_probs, lams_ba, critical_class, w_crit, w_benign)
        res_a["bonferroni_asym_crc"] = evaluate_acceptance_rule(m_ba, te_probs, te_y, critical_class, w_crit, w_benign)

        # 4) Unnormalized Joint Max-Score Conformal (symmetric)
        k_joint = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
        if k_joint > n_cal:
            m_joint = np.zeros((n_test, Q), dtype=bool)
        else:
            q_joint = float(np.quantile(ca_s.max(axis=1), k_joint / n_cal, method="higher"))
            sets_joint = (1.0 - te_probs) <= q_joint
            m_joint = (sets_joint.sum(axis=2) == 1) & (~sets_joint[:, :, critical_class])
        res_a["joint_max_score_sym"] = evaluate_acceptance_rule(m_joint, te_probs, te_y, critical_class, w_crit, w_benign)

        # 5) Symmetric FW-CRC (1-change ablation: direct selective FW-CRC with symmetric costs)
        lam_sym = calibrate_symmetric_fw_crc(ca_probs, ca_y, alpha, critical_class)
        m_sym = accept_symmetric_fw_crc(te_probs, lam_sym, critical_class)
        res_a["symmetric_fw_crc"] = {
            **evaluate_acceptance_rule(m_sym, te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": float("inf") if np.isinf(lam_sym) else round(lam_sym, 6),
        }

        # 6) Pure Uncontrolled Post-Hoc Elkan (2001) at R = w_crit / w_benign
        r_ratio = w_crit / max(w_benign, 1e-12)
        m_elkan = (te_preds != critical_class) & (te_probs[:, :, critical_class] < (1.0 / (1.0 + r_ratio)))
        res_a["elkan_uncontrolled"] = evaluate_acceptance_rule(m_elkan, te_probs, te_y, critical_class, w_crit, w_benign)

        # 7) FW-AMH-CRC Uniform (Ours)
        lam_u = calibrate_amh_crc(ca_probs, ca_y, alpha, v_u, critical_class, w_crit, w_benign)
        res_a["amh_crc_uniform"] = {
            **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_u, lam_u, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": float("inf") if np.isinf(lam_u) else round(lam_u, 6),
        }

        # 8) FW-AMH-CRC Miscalibration-Weighted (Ours, strictly out-of-sample D_aux)
        lam_m = calibrate_amh_crc(ca_probs, ca_y, alpha, v_aux, critical_class, w_crit, w_benign)
        res_a["amh_crc_miscal_weighted"] = {
            **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_aux, lam_m, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": float("inf") if np.isinf(lam_m) else round(lam_m, 6),
        }

        # Optional comparison: in-sample train v_q (demonstrates overfitting distortion)
        if v_ins is not None:
            lam_ins = calibrate_amh_crc(ca_probs, ca_y, alpha, v_ins, critical_class, w_crit, w_benign)
            res_a["amh_crc_miscal_insample"] = {
                **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_ins, lam_ins, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
                "lambda_hat": float("inf") if np.isinf(lam_ins) else round(lam_ins, 6),
            }

        # 9) PAC-AMH-CRC (High-probability 1 - delta = 0.95 via Chernoff-KL RCPS)
        lam_pac = calibrate_pac_amh_crc(ca_probs, ca_y, alpha, pac_delta, v_aux, critical_class, w_crit, w_benign)
        res_a["pac_amh_crc_delta05"] = {
            **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_aux, lam_pac, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": float("inf") if np.isinf(lam_pac) else round(lam_pac, 6),
        }

        out[f"alpha_{alpha:.2f}"] = res_a
    return out


def run_exchangeable_resplits(
    aux_probs: np.ndarray,
    aux_y: np.ndarray,
    pool_probs: np.ndarray,
    pool_y: np.ndarray,
    n_cal: int,
    critical_class: int,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15),
    n_resplits: int = 500,
    w_crit: float = 1.0,
    w_benign: float = 0.02,
    pac_delta: float = 0.05,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Runs `n_resplits` random exchangeable permutations of `cal U test` (keeping model & v_q fixed)
    to empirically verify E[L_FW(X_{n+1}, Y_{n+1}; lam_hat)] <= alpha and measure 95th-pct tail risk.
    """
    rng = np.random.default_rng(seed)
    n_tot, Q, _ = pool_probs.shape
    v_u = np.ones(Q, dtype=np.float64)
    v_aux = fit_miscalibration_weights(aux_probs, aux_y, critical_class)

    methods = [
        "naive_per_head",
        "bonferroni_exact",
        "bonferroni_asym_crc",
        "joint_max_score_sym",
        "symmetric_fw_crc",
        "amh_crc_uniform",
        "amh_crc_miscal_weighted",
        "pac_amh_crc_delta05",
    ]
    # Precompute symmetric non-conformity scores for fast resampling
    pool_s = 1.0 - pool_probs[np.arange(n_tot)[:, None], np.arange(Q)[None, :], pool_y]

    out: Dict[str, Any] = {}
    for alpha in alphas:
        stats: Dict[str, Dict[str, List[float]]] = {
            m: {"risk": [], "cov": [], "sel_acc": [], "leak_rate": []} for m in methods
        }
        k_bonf = int(np.ceil((n_cal + 1) * (1.0 - alpha / Q)))
        k_joint = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
        q_naive_lvl = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)

        for _ in range(n_resplits):
            perm = rng.permutation(n_tot)
            ci, ti = perm[:n_cal], perm[n_cal:]
            ca_p, ca_y, ca_s = pool_probs[ci], pool_y[ci], pool_s[ci]
            te_p, te_y = pool_probs[ti], pool_y[ti]
            n_te = len(ti)

            def _rec(name: str, mask: np.ndarray) -> None:
                ev = evaluate_acceptance_rule(mask, te_p, te_y, critical_class, w_crit, w_benign)
                stats[name]["risk"].append(ev["fw_asym_risk"])
                stats[name]["cov"].append(ev["per_head_coverage"])
                stats[name]["sel_acc"].append(ev["selective_acc"])
                stats[name]["leak_rate"].append(ev["doc_crit_leak_rate"])

            # Naive
            q_n = np.quantile(ca_s, q_naive_lvl, axis=0, method="higher")
            sn = (1.0 - te_p) <= q_n[None, :, None]
            _rec("naive_per_head", (sn.sum(axis=2) == 1) & (~sn[:, :, critical_class]))

            # Bonferroni sym
            if k_bonf > n_cal:
                _rec("bonferroni_exact", np.zeros((n_te, Q), dtype=bool))
            else:
                q_b = np.quantile(ca_s, k_bonf / n_cal, axis=0, method="higher")
                sb = (1.0 - te_p) <= q_b[None, :, None]
                _rec("bonferroni_exact", (sb.sum(axis=2) == 1) & (~sb[:, :, critical_class]))

            # Bonferroni Asym-CRC
            lams_ba = calibrate_bonferroni_asym_crc(ca_p, ca_y, alpha, critical_class, w_crit, w_benign)
            _rec("bonferroni_asym_crc", accept_bonferroni_asym_crc(te_p, lams_ba, critical_class, w_crit, w_benign))

            # Joint Max-Score sym
            if k_joint > n_cal:
                _rec("joint_max_score_sym", np.zeros((n_te, Q), dtype=bool))
            else:
                q_j = float(np.quantile(ca_s.max(axis=1), k_joint / n_cal, method="higher"))
                sj = (1.0 - te_p) <= q_j
                _rec("joint_max_score_sym", (sj.sum(axis=2) == 1) & (~sj[:, :, critical_class]))

            # Symmetric FW-CRC
            lam_s = calibrate_symmetric_fw_crc(ca_p, ca_y, alpha, critical_class)
            _rec("symmetric_fw_crc", accept_symmetric_fw_crc(te_p, lam_s, critical_class))

            # AMH-CRC Uniform
            lam_u = calibrate_amh_crc(ca_p, ca_y, alpha, v_u, critical_class, w_crit, w_benign)
            _rec("amh_crc_uniform", accept_amh_crc(te_p, v_u, lam_u, critical_class, w_crit, w_benign))

            # AMH-CRC Miscal-Weighted (aux)
            lam_m = calibrate_amh_crc(ca_p, ca_y, alpha, v_aux, critical_class, w_crit, w_benign)
            _rec("amh_crc_miscal_weighted", accept_amh_crc(te_p, v_aux, lam_m, critical_class, w_crit, w_benign))

            # PAC-AMH-CRC (delta=0.05)
            lam_pac = calibrate_pac_amh_crc(ca_p, ca_y, alpha, pac_delta, v_aux, critical_class, w_crit, w_benign)
            _rec("pac_amh_crc_delta05", accept_amh_crc(te_p, v_aux, lam_pac, critical_class, w_crit, w_benign))

        out[f"alpha_{alpha:.2f}"] = {}
        for m in methods:
            r_arr = np.array(stats[m]["risk"])
            c_arr = np.array(stats[m]["cov"])
            sa_arr = np.array(stats[m]["sel_acc"])
            lr_arr = np.array(stats[m]["leak_rate"])
            out[f"alpha_{alpha:.2f}"][m] = {
                "fw_asym_risk_mean_pct": round(float(r_arr.mean()) * 100.0, 2),
                "fw_asym_risk_std_pct": round(float(r_arr.std(ddof=1)) * 100.0, 2),
                "fw_asym_risk_p95_pct": round(float(np.quantile(r_arr, 0.95)) * 100.0, 2),
                "frac_splits_le_alpha_pct": round(float((r_arr <= alpha + 1e-12).mean()) * 100.0, 1),
                "per_head_cov_mean_pct": round(float(c_arr.mean()) * 100.0, 2),
                "per_head_cov_std_pct": round(float(c_arr.std(ddof=1)) * 100.0, 2),
                "selective_acc_mean_pct": round(float(sa_arr.mean()) * 100.0, 2),
                "doc_crit_leak_mean_pct": round(float(lr_arr.mean()) * 100.0, 2),
            }
    return out


def run_asymmetry_ratio_ablation(
    aux_probs: np.ndarray,
    aux_y: np.ndarray,
    pool_probs: np.ndarray,
    pool_y: np.ndarray,
    n_cal: int,
    critical_class: int,
    alpha: float = 0.05,
    ratios: tuple[int, ...] = (5, 10, 20, 50),
    n_resplits: int = 200,
    seed: int = 99,
) -> Dict[str, Any]:
    """Sweeps R = w_crit / w_benign in {5, 10, 20, 50} at alpha = 0.05 across exchangeable re-splits."""
    rng = np.random.default_rng(seed)
    n_tot, Q, _ = pool_probs.shape
    v_aux = fit_miscalibration_weights(aux_probs, aux_y, critical_class)
    out: Dict[str, Any] = {}
    for R in ratios:
        wb = 1.0 / float(R)
        risks, covs, sel_accs, leaks = [], [], [], []
        for _ in range(n_resplits):
            perm = rng.permutation(n_tot)
            ci, ti = perm[:n_cal], perm[n_cal:]
            lam = calibrate_amh_crc(pool_probs[ci], pool_y[ci], alpha, v_aux, critical_class, 1.0, wb)
            ev = evaluate_acceptance_rule(
                accept_amh_crc(pool_probs[ti], v_aux, lam, critical_class, 1.0, wb),
                pool_probs[ti],
                pool_y[ti],
                critical_class,
                1.0,
                wb,
            )
            risks.append(ev["fw_asym_risk"])
            covs.append(ev["per_head_coverage"])
            sel_accs.append(ev["selective_acc"])
            leaks.append(ev["doc_crit_leak_rate"])
        out[f"R_{R}"] = {
            "R": R,
            "w_benign": round(wb, 4),
            "benign_constrained": wb > alpha,
            "fw_asym_risk_mean_pct": round(float(np.mean(risks)) * 100.0, 2),
            "fw_asym_risk_std_pct": round(float(np.std(risks, ddof=1)) * 100.0, 2),
            "doc_crit_leak_mean_pct": round(float(np.mean(leaks)) * 100.0, 2),
            "per_head_cov_mean_pct": round(float(np.mean(covs)) * 100.0, 2),
            "selective_acc_mean_pct": round(float(np.mean(sel_accs)) * 100.0, 2),
        }
    return out


def train_and_collect_contractnli(device: torch.device, seed: int, max_len: int = 1024) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"contractnli_long_L{max_len}_seed{seed}.npz"
    if cache_file.exists():
        print(f"  [ContractNLI seed={seed}] Loading cached logits from {cache_file}", flush=True)
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    print(f">>> Training ContractNLI-Long (Q=17, L={max_len}, seed={seed}) with 85/15 train_fit/aux split", flush=True)
    set_seed(seed)
    splits, _ = load_contractnli_long()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok.pad_token_id)

    # Split train into 85% train_fit + 15% held-out aux_miscal (never seen by gradient descent)
    rng = np.random.default_rng(seed)
    n_tr_all = len(splits["train"])
    idx_perm = rng.permutation(n_tr_all)
    n_aux = max(40, int(round(0.15 * n_tr_all)))
    aux_rows = [splits["train"][i] for i in idx_perm[:n_aux]]
    fit_rows = [splits["train"][i] for i in idx_perm[n_aux:]]

    fit_ds = FullDocDataset(fit_rows, tok, max_len)
    aux_ds = FullDocDataset(aux_rows, tok, max_len)
    tr_loader = DataLoader(fit_ds, batch_size=8, shuffle=True, collate_fn=collate)
    fit_eval_loader = DataLoader(fit_ds, batch_size=8, shuffle=False, collate_fn=collate)
    aux_loader = DataLoader(aux_ds, batch_size=8, shuffle=False, collate_fn=collate)
    ca_loader = DataLoader(FullDocDataset(splits["dev"], tok, max_len), batch_size=8, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(FullDocDataset(splits["test"], tok, max_len), batch_size=8, shuffle=False, collate_fn=collate)

    model = MultiHeadClassifier(MODEL_NAME, NUM_HEADS, num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    grad_accum, epochs = 2, 6
    steps = max(1, (len(tr_loader) // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(steps * 0.1)), steps)
    amp = device.type in ("mps", "cuda")

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        tot = 0.0
        for step, b in enumerate(tr_loader):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = F.cross_entropy(logits.float().reshape(-1, 3), b["y"].to(device).reshape(-1)) / grad_accum
            loss.backward()
            tot += float(loss.item()) * grad_accum
            if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        print(f"  [ContractNLI seed={seed}] ep {ep+1}/{epochs} loss={tot/len(tr_loader):.4f}", flush=True)

    def collect(loader):
        model.eval()
        ls, ys = [], []
        with torch.no_grad():
            for b in loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                ls.append(logits.float().cpu().numpy())
                ys.append(b["y"].numpy())
        return np.concatenate(ls), np.concatenate(ys)

    fit_l, fit_y = collect(fit_eval_loader)
    aux_l, aux_y = collect(aux_loader)
    ca_l, ca_y = collect(ca_loader)
    te_l, te_y = collect(te_loader)

    del model, opt, sched
    if device.type == "mps":
        torch.mps.empty_cache()

    arrays = {
        "fit_l": fit_l, "fit_y": fit_y,
        "aux_l": aux_l, "aux_y": aux_y,
        "ca_l": ca_l, "ca_y": ca_y,
        "te_l": te_l, "te_y": te_y,
    }
    np.savez_compressed(cache_file, **arrays)
    return arrays


class GoEmotionsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[List[int]], tok: Any, max_len: int = 128, num_heads: int = 28):
        self.ids, self.mask, self.y = [], [], []
        for txt, lbls in zip(texts, labels):
            enc = tok(txt, truncation=True, max_length=max_len)
            self.ids.append(enc["input_ids"])
            self.mask.append(enc["attention_mask"])
            vec = [0] * num_heads
            for l in lbls:
                if 0 <= int(l) < num_heads:
                    vec[int(l)] = 1
            self.y.append(vec)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return {"input_ids": self.ids[i], "attention_mask": self.mask[i], "y": self.y[i]}


def _load_goemotions_tsv(split_name: str, cache_dir: Path) -> tuple[List[str], List[List[int]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"{split_name}.tsv"
    if not local_path.exists():
        url = f"https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/{split_name}.tsv"
        urllib.request.urlretrieve(url, local_path)
    texts, labels = [], []
    for line in local_path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        texts.append(parts[0])
        labels.append([int(x) for x in parts[1].split(",") if x.strip().isdigit()])
    return texts, labels


def train_and_collect_goemotions(device: torch.device, seed: int = 42) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"goemotions_Q28_seed{seed}.npz"
    if cache_file.exists():
        print(f"  [GoEmotions seed={seed}] Loading cached logits from {cache_file}", flush=True)
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    print(f">>> Training GoEmotions (Q=28, seed={seed}) with 6800 train_fit + 1200 aux_miscal", flush=True)
    set_seed(seed)
    cache_dir = Path("/tmp/goemotions_tsv")
    tr_texts, tr_labels = _load_goemotions_tsv("train", cache_dir)
    va_texts, va_labels = _load_goemotions_tsv("dev", cache_dir)
    te_texts, te_labels = _load_goemotions_tsv("test", cache_dir)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok.pad_token_id)

    rng = np.random.default_rng(seed)
    tr_all_idx = rng.choice(len(tr_texts), size=min(8000, len(tr_texts)), replace=False)
    aux_idx = tr_all_idx[:1200]
    fit_idx = tr_all_idx[1200:]
    va_idx = rng.choice(len(va_texts), size=min(1000, len(va_texts)), replace=False)

    fit_ds = GoEmotionsDataset([tr_texts[i] for i in fit_idx], [tr_labels[i] for i in fit_idx], tok)
    aux_ds = GoEmotionsDataset([tr_texts[i] for i in aux_idx], [tr_labels[i] for i in aux_idx], tok)
    tr_loader = DataLoader(fit_ds, batch_size=32, shuffle=True, collate_fn=collate)
    fit_eval_loader = DataLoader(fit_ds, batch_size=64, shuffle=False, collate_fn=collate)
    aux_loader = DataLoader(aux_ds, batch_size=64, shuffle=False, collate_fn=collate)
    ca_loader = DataLoader(GoEmotionsDataset([va_texts[i] for i in va_idx], [va_labels[i] for i in va_idx], tok), batch_size=64, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(GoEmotionsDataset(te_texts, te_labels, tok), batch_size=64, shuffle=False, collate_fn=collate)

    model = MultiHeadClassifier(MODEL_NAME, num_heads=28, num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    epochs = 3
    steps = max(1, len(tr_loader) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(steps * 0.1)), steps)
    amp = device.type in ("mps", "cuda")

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for b in tr_loader:
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = F.cross_entropy(logits.float().reshape(-1, 2), b["y"].to(device).reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
        print(f"  [GoEmotions Q=28] ep {ep+1}/{epochs} loss={tot/len(tr_loader):.4f}", flush=True)

    def collect(loader):
        model.eval()
        ls, ys = [], []
        with torch.no_grad():
            for b in loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
                ls.append(logits.float().cpu().numpy())
                ys.append(b["y"].numpy())
        return np.concatenate(ls), np.concatenate(ys)

    fit_l, fit_y = collect(fit_eval_loader)
    aux_l, aux_y = collect(aux_loader)
    ca_l, ca_y = collect(ca_loader)
    te_l, te_y = collect(te_loader)

    del model, opt, sched
    if device.type == "mps":
        torch.mps.empty_cache()

    arrays = {
        "fit_l": fit_l, "fit_y": fit_y,
        "aux_l": aux_l, "aux_y": aux_y,
        "ca_l": ca_l, "ca_y": ca_y,
        "te_l": te_l, "te_y": te_y,
    }
    np.savez_compressed(cache_file, **arrays)
    return arrays


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    seeds = [42, 1337, 2026]

    # --- Benchmark A: ContractNLI-Long (3 seeds + 500 resplits + R ablation) ---
    cnli_per_seed: Dict[str, Any] = {}
    for s in seeds:
        arr = train_and_collect_contractnli(device, seed=s, max_len=1024)
        fit_p, aux_p, ca_p, te_p = softmax_np(arr["fit_l"]), softmax_np(arr["aux_l"]), softmax_np(arr["ca_l"]), softmax_np(arr["te_l"])
        pool_p = np.concatenate([ca_p, te_p], axis=0)
        pool_y = np.concatenate([arr["ca_y"], arr["te_y"]], axis=0)
        cnli_per_seed[f"seed_{s}"] = {
            "official_split": evaluate_all_methods(
                aux_p, arr["aux_y"], ca_p, arr["ca_y"], te_p, arr["te_y"],
                critical_class=2, in_sample_probs=fit_p, in_sample_y=arr["fit_y"],
            ),
            "resplits_500": run_exchangeable_resplits(
                aux_p, arr["aux_y"], pool_p, pool_y, n_cal=int(arr["ca_y"].shape[0]),
                critical_class=2, n_resplits=500, seed=2000 + s,
            ),
            "ablation_R_alpha05": run_asymmetry_ratio_ablation(
                aux_p, arr["aux_y"], pool_p, pool_y, n_cal=int(arr["ca_y"].shape[0]),
                critical_class=2, alpha=0.05, n_resplits=200, seed=3000 + s,
            ),
        }

    # Aggregate 3-seed mean +/- std across the 500-resplit averages
    cnli_agg_resplits: Dict[str, Any] = {}
    for a_key in ("alpha_0.05", "alpha_0.10", "alpha_0.15"):
        cnli_agg_resplits[a_key] = {}
        method_names = list(cnli_per_seed["seed_42"]["resplits_500"][a_key].keys())
        for m in method_names:
            risks = [cnli_per_seed[f"seed_{s}"]["resplits_500"][a_key][m]["fw_asym_risk_mean_pct"] for s in seeds]
            p95s = [cnli_per_seed[f"seed_{s}"]["resplits_500"][a_key][m]["fw_asym_risk_p95_pct"] for s in seeds]
            covs = [cnli_per_seed[f"seed_{s}"]["resplits_500"][a_key][m]["per_head_cov_mean_pct"] for s in seeds]
            sacs = [cnli_per_seed[f"seed_{s}"]["resplits_500"][a_key][m]["selective_acc_mean_pct"] for s in seeds]
            leaks = [cnli_per_seed[f"seed_{s}"]["resplits_500"][a_key][m]["doc_crit_leak_mean_pct"] for s in seeds]
            cnli_agg_resplits[a_key][m] = {
                "fw_asym_risk_mean_pct": round(float(np.mean(risks)), 2),
                "fw_asym_risk_seed_std_pct": round(float(np.std(risks, ddof=1)), 2),
                "fw_asym_risk_p95_mean_pct": round(float(np.mean(p95s)), 2),
                "per_head_cov_mean_pct": round(float(np.mean(covs)), 2),
                "per_head_cov_seed_std_pct": round(float(np.std(covs, ddof=1)), 2),
                "selective_acc_mean_pct": round(float(np.mean(sacs)), 2),
                "doc_crit_leak_mean_pct": round(float(np.mean(leaks)), 2),
            }

    # --- Benchmark B: GoEmotions (Q=28, aux split + 500 resplits) ---
    ge_arr = train_and_collect_goemotions(device, seed=42)
    ge_fit_p, ge_aux_p, ge_ca_p, ge_te_p = (
        softmax_np(ge_arr["fit_l"]),
        softmax_np(ge_arr["aux_l"]),
        softmax_np(ge_arr["ca_l"]),
        softmax_np(ge_arr["te_l"]),
    )
    ge_pool_p = np.concatenate([ge_ca_p, ge_te_p], axis=0)
    ge_pool_y = np.concatenate([ge_arr["ca_y"], ge_arr["te_y"]], axis=0)
    goemotions_out = {
        "dataset": "GoEmotions (simplified)",
        "Q": 28,
        "K": 2,
        "n_train_fit": int(ge_arr["fit_y"].shape[0]),
        "n_aux": int(ge_arr["aux_y"].shape[0]),
        "n_cal": int(ge_arr["ca_y"].shape[0]),
        "n_test": int(ge_arr["te_y"].shape[0]),
        "official_split": evaluate_all_methods(
            ge_aux_p, ge_arr["aux_y"], ge_ca_p, ge_arr["ca_y"], ge_te_p, ge_arr["te_y"],
            critical_class=1, in_sample_probs=ge_fit_p, in_sample_y=ge_arr["fit_y"],
        ),
        "resplits_500": run_exchangeable_resplits(
            ge_aux_p, ge_arr["aux_y"], ge_pool_p, ge_pool_y, n_cal=int(ge_arr["ca_y"].shape[0]),
            critical_class=1, n_resplits=500, seed=4042,
        ),
    }

    out = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "contractnli_long_Q17": {
            "dataset": "ContractNLI-Long",
            "Q": 17,
            "K": 3,
            "seeds": seeds,
            "n_cal": 61,
            "n_test": 123,
            "agg_3seed_500resplits": cnli_agg_resplits,
            "per_seed": cnli_per_seed,
        },
        "goemotions_Q28": goemotions_out,
    }
    Path("exp3_real_datasets_results.json").write_text(json.dumps(out, indent=2))
    print(f"DONE exp3 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
