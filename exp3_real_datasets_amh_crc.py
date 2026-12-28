#!/usr/bin/env python3
"""
Experiment 3 (Real Multi-Head NLP Benchmarks for AMH-CRC):
  Benchmark A: ContractNLI-Long (Q=17 legal obligation heads, 3-class, n_cal=61, n_test=123, L=1024)
  Benchmark B: GoEmotions (Google Research, Q=28 correlated emotion heads, binary, n_cal=1000, n_test=5427)

Compares across target document-level asymmetric risk alpha in {0.05, 0.10, 0.15}:
  1. Naive Per-Head Split Conformal (symmetric)
  2. Exact Finite-Sample Bonferroni Conformal (alpha / Q)
  3. Unnormalized Joint Max-Score Conformal (symmetric)
  4. Uncontrolled Post-Hoc Elkan (2001) (R=50)
  5. FW-AMH-CRC Uniform (Ours, v_q = 1)
  6. FW-AMH-CRC Miscalibration-Weighted (Ours, train-estimated v_q)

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
    calibrate_amh_crc,
    compute_elkan_risk_scores,
    evaluate_acceptance_rule,
    fit_miscalibration_weights,
)

MODEL_NAME = "jhu-clsp/mmBERT-small"
NUM_HEADS = 17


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
    zip_path = hf_hub_download("kiddothe2b/contract-nli", "contract_nli.zip", repo_type="dataset")
    label_map = {"neutral": 0, "entailment": 1, "contradiction": 2}
    docs: Dict[Tuple[str, str], Dict[str, Any]] = {}
    hyps_set = set()
    with zipfile.ZipFile(zip_path) as z:
        for line in z.read("contract_nli_long.jsonl").decode("utf-8").splitlines():
            row = json.loads(line)
            subset = row["subset"]
            prem = row["premise"]
            hyp = row["hypothesis"]
            hyps_set.add(hyp)
            key = (subset, prem)
            if key not in docs:
                docs[key] = {"subset": subset, "premise": prem, "labels": {}}
            docs[key]["labels"][hyp] = label_map[row["label"].lower()]
    hyps = sorted(hyps_set)
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for d in docs.values():
        if len(d["labels"]) == len(hyps):
            splits[d["subset"]].append({"text": d["premise"], "y": [d["labels"][h] for h in hyps]})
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


class MultiHead17Model(nn.Module):
    def __init__(self, backbone_name: str, num_heads: int = NUM_HEADS):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        h = self.encoder.config.hidden_size
        self.heads = nn.ModuleList([nn.Linear(h, 3) for _ in range(num_heads)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mp = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.stack([head(mp) for head in self.heads], dim=1)


def evaluate_all_methods(
    tr_probs: np.ndarray,
    tr_y: np.ndarray,
    ca_probs: np.ndarray,
    ca_y: np.ndarray,
    te_probs: np.ndarray,
    te_y: np.ndarray,
    critical_class: int,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.15),
    w_crit: float = 1.0,
    w_benign: float = 0.02,
) -> Dict[str, Any]:
    n_cal, Q, _ = ca_probs.shape
    n_test = te_probs.shape[0]
    ca_s = 1.0 - ca_probs[np.arange(n_cal)[:, None], np.arange(Q)[None, :], ca_y]
    te_preds, te_r = compute_elkan_risk_scores(te_probs, critical_class, w_crit, w_benign)
    v_u = np.ones(Q, dtype=np.float64)
    v_m = fit_miscalibration_weights(tr_probs, tr_y, critical_class)

    out: Dict[str, Any] = {}
    for alpha in alphas:
        res_a: Dict[str, Any] = {}

        # 1) Naive Per-Head Split Conformal
        q_lvl = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_naive = np.array([np.quantile(ca_s[:, q], q_lvl, method="higher") for q in range(Q)])
        sets_naive = (1.0 - te_probs) <= q_naive[None, :, None]
        m_naive = (sets_naive.sum(axis=2) == 1) & (~sets_naive[:, :, critical_class])
        res_a["naive_per_head"] = evaluate_acceptance_rule(m_naive, te_probs, te_y, critical_class, w_crit, w_benign)

        # 2) Exact Finite-Sample Bonferroni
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

        # 3) Unnormalized Joint Max-Score Conformal (symmetric)
        k_joint = int(np.ceil((n_cal + 1) * (1.0 - alpha)))
        if k_joint > n_cal:
            m_joint = np.zeros((n_test, Q), dtype=bool)
        else:
            q_joint = float(np.quantile(ca_s.max(axis=1), k_joint / n_cal, method="higher"))
            sets_joint = (1.0 - te_probs) <= q_joint
            m_joint = (sets_joint.sum(axis=2) == 1) & (~sets_joint[:, :, critical_class])
        res_a["joint_max_score_sym"] = evaluate_acceptance_rule(m_joint, te_probs, te_y, critical_class, w_crit, w_benign)

        # 4) Pure Uncontrolled Post-Hoc Elkan (2001) at R=50 (p_crit < 1/(1+50), no extra confidence gate)
        m_elkan = (te_preds != critical_class) & (te_probs[:, :, critical_class] < (1.0 / 51.0))
        res_a["elkan_uncontrolled_R50"] = evaluate_acceptance_rule(m_elkan, te_probs, te_y, critical_class, w_crit, w_benign)

        # 5) FW-AMH-CRC Uniform (Ours, strict `<` left-continuous)
        lam_u = calibrate_amh_crc(ca_probs, ca_y, alpha, v_u, critical_class, w_crit, w_benign, "fw")
        res_a["amh_crc_uniform"] = {
            **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_u, lam_u, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": round(lam_u, 6),
        }

        # 6) FW-AMH-CRC Miscalibration-Weighted (Ours, strict `<` left-continuous)
        lam_m = calibrate_amh_crc(ca_probs, ca_y, alpha, v_m, critical_class, w_crit, w_benign, "fw")
        res_a["amh_crc_miscal_weighted"] = {
            **evaluate_acceptance_rule(accept_amh_crc(te_probs, v_m, lam_m, critical_class, w_crit, w_benign), te_probs, te_y, critical_class, w_crit, w_benign),
            "lambda_hat": round(lam_m, 6),
        }

        out[f"alpha_{alpha:.2f}"] = res_a
    return out


def run_contractnli_long_amh(device: torch.device, seed: int = 42, max_len: int = 1024) -> Dict[str, Any]:
    print(f">>> Benchmark A: ContractNLI-Long (Q=17, L={max_len}, seed={seed})", flush=True)
    set_seed(seed)
    splits, _ = load_contractnli_long()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok.pad_token_id)

    tr_ds = FullDocDataset(splits["train"], tok, max_len)
    tr_loader = DataLoader(tr_ds, batch_size=8, shuffle=True, collate_fn=collate)
    tr_eval_loader = DataLoader(tr_ds, batch_size=8, shuffle=False, collate_fn=collate)
    ca_loader = DataLoader(FullDocDataset(splits["dev"], tok, max_len), batch_size=8, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(FullDocDataset(splits["test"], tok, max_len), batch_size=8, shuffle=False, collate_fn=collate)

    model = MultiHead17Model(MODEL_NAME, NUM_HEADS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    grad_accum, epochs = 2, 6
    steps = max(1, (len(tr_loader) // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, max(1, int(steps * 0.1)), steps)
    amp = device.type in ("mps", "cuda")

    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        for step, b in enumerate(tr_loader):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = F.cross_entropy(logits.float().reshape(-1, 3), b["y"].to(device).reshape(-1)) / grad_accum
            loss.backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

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

    tr_l, tr_y = collect(tr_eval_loader)
    ca_l, ca_y = collect(ca_loader)
    te_l, te_y = collect(te_loader)

    # Strictly NO calibration fitting on `cal` — preserves exact Theorem 1 exchangeability!
    tr_p = softmax_np(tr_l)
    ca_p = softmax_np(ca_l)
    te_p = softmax_np(te_l)

    del model, opt, sched
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "dataset": "ContractNLI-Long",
        "Q": 17,
        "n_cal": int(ca_y.shape[0]),
        "n_test": int(te_y.shape[0]),
        "temperature_scaling": "none (strictly exchangeable raw softmax)",
        "results": evaluate_all_methods(tr_p, tr_y, ca_p, ca_y, te_p, te_y, critical_class=2),
    }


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


class MultiHeadBinaryModel(nn.Module):
    def __init__(self, backbone_name: str, num_heads: int = 28):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        h = self.encoder.config.hidden_size
        self.num_heads = num_heads
        self.heads = nn.ModuleList([nn.Linear(h, 2) for _ in range(num_heads)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        mp = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.stack([head(mp) for head in self.heads], dim=1)  # [B, Q, 2]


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


def run_goemotions_amh(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print(f">>> Benchmark B: GoEmotions (Q=28 heads, seed={seed})", flush=True)
    set_seed(seed)
    cache_dir = Path("/tmp/goemotions_tsv")
    tr_texts, tr_labels = _load_goemotions_tsv("train", cache_dir)
    va_texts, va_labels = _load_goemotions_tsv("dev", cache_dir)
    te_texts, te_labels = _load_goemotions_tsv("test", cache_dir)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok.pad_token_id)

    rng = np.random.default_rng(seed)
    tr_idx = rng.choice(len(tr_texts), size=min(8000, len(tr_texts)), replace=False)
    va_idx = rng.choice(len(va_texts), size=min(1000, len(va_texts)), replace=False)

    tr_ds = GoEmotionsDataset([tr_texts[i] for i in tr_idx], [tr_labels[i] for i in tr_idx], tok)
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, collate_fn=collate)
    tr_eval_loader = DataLoader(tr_ds, batch_size=64, shuffle=False, collate_fn=collate)
    ca_loader = DataLoader(GoEmotionsDataset([va_texts[i] for i in va_idx], [va_labels[i] for i in va_idx], tok), batch_size=64, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(GoEmotionsDataset(te_texts, te_labels, tok), batch_size=64, shuffle=False, collate_fn=collate)

    model = MultiHeadBinaryModel(MODEL_NAME, num_heads=28).to(device)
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

    tr_l, tr_y = collect(tr_eval_loader)
    ca_l, ca_y = collect(ca_loader)
    te_l, te_y = collect(te_loader)

    # Strictly NO calibration fitting on `cal` — preserves exact Theorem 1 exchangeability!
    tr_p = softmax_np(tr_l)
    ca_p = softmax_np(ca_l)
    te_p = softmax_np(te_l)

    return {
        "dataset": "GoEmotions (simplified)",
        "Q": 28,
        "n_cal": int(ca_y.shape[0]),
        "n_test": int(te_y.shape[0]),
        "temperature_scaling": "none (strictly exchangeable raw softmax)",
        # Critical class = 1 (present emotion/flag: missing a true flag costs 50x vs abstaining)
        "results": evaluate_all_methods(tr_p, tr_y, ca_p, ca_y, te_p, te_y, critical_class=1),
    }


def main() -> None:
    t0 = time.perf_counter()
    device = get_device()
    out = {
        "elapsed_s": 0.0,
        "contractnli_long_Q17": run_contractnli_long_amh(device, seed=42, max_len=1024),
        "goemotions_Q28": run_goemotions_amh(device, seed=42),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    Path("exp3_real_datasets_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
