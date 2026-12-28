#!/usr/bin/env python3
"""
Experiment 4 (Large-Scale Multi-Class Real Benchmark for AMH-CRC v1.1.0):
  Benchmark C: nvidia/HelpSteer2 (CC-BY-4.0, public, Q=5 dense 5-class quality heads:
               helpfulness, correctness, coherence, complexity, verbosity; scores 0..4;
               critical class c* = 0 indicating severe response failure/defect).

Protocol (strictly exchangeable, zero calibration-set parameter fitting):
  - Splits train.jsonl.gz + validation.jsonl.gz into strictly disjoint exchangeable sets:
      train_fit = 8,000 | aux_miscal = 1,500 (held out from gradient descent)
      cal = 1,000 | test = 4,000
  - Shared jhu-clsp/mmBERT-small encoder with Q=5 linear 5-class heads (L=256, 3 epochs)
  - Evaluates all 9 methods across alpha in {0.05, 0.10, 0.15}
  - 500 exchangeable cal/test re-splits (1,000 / 4,000)
  - Asymmetry ratio ablation R in {5, 10, 20, 50} at alpha = 0.05

License: MIT (c) 2026 Carlo Maria Valla
"""
from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from exp3_real_datasets_amh_crc import (
    CACHE_DIR,
    MODEL_NAME,
    MultiHeadClassifier,
    evaluate_all_methods,
    get_device,
    make_collate,
    run_asymmetry_ratio_ablation,
    run_exchangeable_resplits,
    set_seed,
    softmax_np,
)

HEAD_NAMES = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def load_helpsteer2_rows() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fname in ("train.jsonl.gz", "validation.jsonl.gz"):
        p = hf_hub_download("nvidia/HelpSteer2", fname, repo_type="dataset")
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if all(k in r and r[k] is not None for k in HEAD_NAMES):
                    y = [int(r[k]) for k in HEAD_NAMES]
                    if all(0 <= v <= 4 for v in y):
                        text = f"Prompt: {r['prompt']}\nResponse: {r['response']}"
                        rows.append({"text": text, "y": y})
    return rows


class HelpSteer2Dataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tok: Any, max_len: int = 256):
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


def train_and_collect_helpsteer2(device: torch.device, seed: int = 42, max_len: int = 256) -> Dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"helpsteer2_Q5_K5_seed{seed}.npz"
    if cache_file.exists():
        print(f"  [HelpSteer2 seed={seed}] Loading cached logits from {cache_file}", flush=True)
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    print(f">>> Training HelpSteer2 (Q=5, K=5, L={max_len}, seed={seed})", flush=True)
    set_seed(seed)
    rows = load_helpsteer2_rows()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(rows))

    n_fit, n_aux, n_cal, n_test = 8000, 1500, 1000, 4000
    assert len(rows) >= n_fit + n_aux + n_cal + n_test, f"Not enough rows: {len(rows)}"

    fit_rows = [rows[i] for i in perm[:n_fit]]
    aux_rows = [rows[i] for i in perm[n_fit : n_fit + n_aux]]
    ca_rows = [rows[i] for i in perm[n_fit + n_aux : n_fit + n_aux + n_cal]]
    te_rows = [rows[i] for i in perm[n_fit + n_aux + n_cal : n_fit + n_aux + n_cal + n_test]]

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate = make_collate(tok.pad_token_id)

    fit_ds = HelpSteer2Dataset(fit_rows, tok, max_len)
    tr_loader = DataLoader(fit_ds, batch_size=32, shuffle=True, collate_fn=collate)
    fit_eval_loader = DataLoader(fit_ds, batch_size=64, shuffle=False, collate_fn=collate)
    aux_loader = DataLoader(HelpSteer2Dataset(aux_rows, tok, max_len), batch_size=64, shuffle=False, collate_fn=collate)
    ca_loader = DataLoader(HelpSteer2Dataset(ca_rows, tok, max_len), batch_size=64, shuffle=False, collate_fn=collate)
    te_loader = DataLoader(HelpSteer2Dataset(te_rows, tok, max_len), batch_size=64, shuffle=False, collate_fn=collate)

    model = MultiHeadClassifier(MODEL_NAME, num_heads=5, num_classes=5).to(device)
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
            loss = F.cross_entropy(logits.float().reshape(-1, 5), b["y"].to(device).reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
        print(f"  [HelpSteer2 Q=5,K=5] ep {ep+1}/{epochs} loss={tot/len(tr_loader):.4f}", flush=True)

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
    arr = train_and_collect_helpsteer2(device, seed=42, max_len=256)
    fit_p, aux_p, ca_p, te_p = (
        softmax_np(arr["fit_l"]),
        softmax_np(arr["aux_l"]),
        softmax_np(arr["ca_l"]),
        softmax_np(arr["te_l"]),
    )
    pool_p = np.concatenate([ca_p, te_p], axis=0)
    pool_y = np.concatenate([arr["ca_y"], arr["te_y"]], axis=0)

    out = {
        "elapsed_s": 0.0,
        "dataset": "nvidia/HelpSteer2",
        "heads": HEAD_NAMES,
        "Q": 5,
        "K": 5,
        "critical_class": 0,
        "n_train_fit": int(arr["fit_y"].shape[0]),
        "n_aux": int(arr["aux_y"].shape[0]),
        "n_cal": int(arr["ca_y"].shape[0]),
        "n_test": int(arr["te_y"].shape[0]),
        "official_split": evaluate_all_methods(
            aux_p, arr["aux_y"], ca_p, arr["ca_y"], te_p, arr["te_y"],
            critical_class=0, in_sample_probs=fit_p, in_sample_y=arr["fit_y"],
        ),
        "resplits_500": run_exchangeable_resplits(
            aux_p, arr["aux_y"], pool_p, pool_y, n_cal=int(arr["ca_y"].shape[0]),
            critical_class=0, n_resplits=500, seed=5042,
        ),
        "ablation_R_alpha05": run_asymmetry_ratio_ablation(
            aux_p, arr["aux_y"], pool_p, pool_y, n_cal=int(arr["ca_y"].shape[0]),
            critical_class=0, alpha=0.05, n_resplits=200, seed=6042,
        ),
    }
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    Path("exp4_helpsteer2_results.json").write_text(json.dumps(out, indent=2))
    print(f"DONE exp4 in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
