#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation and training script for HLAGroove-MCNN+Gate (v5.2).

What it does:
  1. Splits the benchmark by source protein (character-code sum of the protein identifier, modulo 2):
     even parity = training pool (124,713 pairs), odd parity with no_overlap = 1 = test set (99,308 pairs).
  2. eval mode: loads the five fold checkpoints, sets the decision threshold by maximising the MCC on the
     out-of-fold training scores, and prints sensitivity, specificity, accuracy, MCC, AUROC and AUPRC for the standard,
     anchor-matched and rare-anchor tiers, for the six-allele panel and for all 24 alleles.
  3. train mode: trains five protein-disjoint folds (seed 42, unweighted binary cross-entropy) and saves a NEW checkpoint
     to --output (the shipped checkpoint is never overwritten).

What it does not do (these results of the manuscript are not computed here):
  non-anchor controls (P4 + P6, P3 + P5), the P2-only and PΩ-only tiers, the homology and flank purge, bootstrap
  intervals, comparison with the reference predictors, the external sets, five-seed runs (seeds 42, 100, 200, 300, 400),
  and the ablation variants.

Data: the benchmark files are not part of this repository; --data-dir must contain baselines_el.csv.
"""
import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

from hlagroove_mcnn_v5_model import AA_LIST, AA_TO_IDX, HLAGrooveMCNNv5

SEED = 42
AA_PHYSICO = {
    "A": [1.8, 88.6, 0.0, 0.0, 0.0, 1.42, 0.83],
    "C": [2.5, 108.5, 0.0, 0.0, 0.0, 1.42 * 0 + 0.70, 1.19],
    "D": [-3.5, 111.1, -1.0, 1.0, 0.0, 1.01, 0.54],
    "E": [-3.5, 138.4, -1.0, 1.0, 0.0, 1.51, 0.37],
    "F": [2.8, 189.9, 0.0, 0.0, 1.0, 1.13, 1.38],
    "G": [-0.4, 60.1, 0.0, 0.0, 0.0, 0.57, 0.75],
    "H": [-3.2, 153.2, 0.5, 1.0, 1.0, 1.00, 0.87],
    "I": [4.5, 166.7, 0.0, 0.0, 0.0, 1.08, 1.60],
    "K": [-3.9, 168.6, 1.0, 1.0, 0.0, 1.16, 0.74],
    "L": [3.8, 166.7, 0.0, 0.0, 0.0, 1.21, 1.30],
    "M": [1.9, 162.9, 0.0, 0.0, 0.0, 1.45, 1.05],
    "N": [-3.5, 114.1, 0.0, 1.0, 0.0, 0.67, 0.89],
    "P": [-1.6, 112.7, 0.0, 0.0, 0.0, 0.57, 0.55],
    "Q": [-3.5, 143.8, 0.0, 1.0, 0.0, 1.11, 1.10],
    "R": [-4.5, 173.4, 1.0, 1.0, 0.0, 0.98, 0.93],
    "S": [-0.8, 89.0, 0.0, 1.0, 0.0, 0.77, 0.75],
    "T": [-0.7, 116.1, 0.0, 1.0, 0.0, 0.83, 1.19],
    "V": [4.2, 140.0, 0.0, 0.0, 0.0, 1.06, 1.70],
    "W": [-0.9, 227.8, 0.0, 0.0, 1.0, 1.08, 1.37],
    "Y": [-1.3, 193.6, 0.0, 1.0, 1.0, 0.69, 1.47],
}
PHYS_MAT = np.zeros((22, 7), dtype=np.float32)
for _aa, _idx in AA_TO_IDX.items():
    PHYS_MAT[_idx] = np.array(AA_PHYSICO[_aa], dtype=np.float32)
PHYS_MAT[:20] = (PHYS_MAT[:20] - PHYS_MAT[:20].mean(axis=0, keepdims=True)) / (PHYS_MAT[:20].std(axis=0, keepdims=True) + 1e-6)

BLOSUM62_RAW = np.array([
    [ 4, 0,-2,-1,-2, 0,-2,-1,-1,-1,-1,-2,-1,-1,-1, 1, 0, 0,-3,-2],
    [ 0, 9,-3,-4,-2,-3,-3,-1,-3,-1,-1,-3,-3,-3,-3,-1,-1,-1,-2,-2],
    [-2,-3, 6, 2,-3,-1,-1,-3,-1,-4,-3, 1,-1, 0,-2, 0,-1,-3,-4,-3],
    [-1,-4, 2, 5,-3,-2, 0,-3, 1,-3,-2, 0,-1, 2, 0, 0,-1,-2,-3,-2],
    [-2,-2,-3,-3, 6,-3,-1, 0,-3, 0, 0,-3,-4,-3,-3,-2,-2,-1, 1, 3],
    [ 0,-3,-1,-2,-3, 6,-2,-4,-2,-4,-3, 0,-2,-2,-2, 0,-2,-3,-2,-3],
    [-2,-3,-1, 0,-1,-2, 8,-3,-1,-3,-2, 1,-2, 0, 0,-1,-2,-3,-2, 2],
    [-1,-1,-3,-3, 0,-4,-3, 4,-3, 2, 1,-3,-3,-3,-3,-2,-1, 3,-3,-1],
    [-1,-3,-1, 1,-3,-2,-1,-3, 5,-2,-1, 0,-1, 1, 2, 0,-1,-2,-3,-2],
    [-1,-1,-4,-3, 0,-4,-3, 2,-2, 4, 2,-3,-3,-2,-2,-2,-1, 1,-2,-1],
    [-1,-1,-3,-2, 0,-3,-2, 1,-1, 2, 5,-2,-2, 0,-1,-1,-1, 1,-1,-1],
    [-2,-3, 1, 0,-3, 0, 1,-3, 0,-3,-2, 6,-2, 0, 0, 1, 0,-3,-4,-2],
    [-1,-3,-1,-1,-4,-2,-2,-3,-1,-3,-2,-2, 7,-1,-2,-1,-1,-2,-4,-3],
    [-1,-3, 0, 2,-3,-2, 0,-3, 1,-2, 0, 0,-1, 5, 1, 0,-1,-2,-2,-1],
    [-1,-3,-2, 0,-3,-2, 0,-3, 2,-2,-1, 0,-2, 1, 5,-1,-1,-3,-3,-2],
    [ 1,-1, 0, 0,-2, 0,-1,-2, 0,-2,-1, 1,-1, 0,-1, 4, 1,-2,-3,-2],
    [ 0,-1,-1,-1,-2,-2,-2,-1,-1,-1,-1, 0,-1,-1,-1, 1, 5, 0,-2,-2],
    [ 0,-1,-3,-2,-1,-3,-3, 3,-2, 1, 1,-3,-2,-2,-3,-2, 0, 4,-3,-1],
    [-3,-2,-4,-3, 1,-2,-2,-3,-3,-2,-1,-4,-4,-2,-3,-3,-2,-3,11, 2],
    [-2,-2,-3,-2, 3,-3, 2,-1,-2,-1,-1,-2,-3,-1,-2,-2,-2,-1, 2, 7],
], dtype=np.float32) / 5.0

EMBED_49 = np.zeros((22, 49), dtype=np.float32)
for _i in range(22):
    EMBED_49[_i, _i] = 1.0
EMBED_49[:20, 22:42] = BLOSUM62_RAW
EMBED_49[:, 42:49] = PHYS_MAT
EMBED_29_FLANK = np.concatenate([EMBED_49[:, :22], EMBED_49[:, 42:49]], axis=1)


def set_all_seeds(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def normalize_hla_name(raw_mhc: str) -> str:
    s = str(raw_mhc).strip().upper().replace("*", "")
    if s.startswith("HLA-"):
        body = s[4:]
    elif len(s) >= 2 and (s[0] in ("A", "B", "C")) and (s[1].isdigit() or s[1] == ":"):
        body = s
    else:
        return s
    if ":" not in body and len(body) >= 5 and body[0] in ("A", "B", "C") and body[1:5].isdigit():
        body = f"{body[0]}{body[1:3]}:{body[3:5]}"
    parts = body.split(":")
    if len(parts) >= 2:
        body = f"{parts[0]}:{parts[1]}"
    return f"HLA-{body}"


def opt_mcc_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    qs = np.unique(np.quantile(scores, np.linspace(0.50, 0.995, 160)))
    best_th, best_m = float(np.median(scores)), -1.0
    for th in qs:
        m = matthews_corrcoef(y_true, (scores >= th).astype(int))
        if m > best_m:
            best_m, best_th = float(m), float(th)
    return best_th


def six_metrics(y_true: np.ndarray, scores: np.ndarray, th: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    preds = (scores >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "Sens.": round(float(tp / max(tp + fn, 1)), 4),
        "Spec.": round(float(tn / max(tn + fp, 1)), 4),
        "Acc.": round(float((tp + tn) / len(y_true)), 4),
        "MCC": round(float(matthews_corrcoef(y_true, preds)), 4),
        "AUROC": round(float(roc_auc_score(y_true, scores)), 4),
        "AUPRC": round(float(average_precision_score(y_true, scores)), 4),
    }


def encode_joint_tensors(df: pd.DataFrame, allele_grv34: dict, has_long_training: bool = False):
    n = len(df)
    peps = df["pep"].astype(str).str.strip().str.upper().tolist()
    mhcs = df["mhc_clean"].astype(str).str.strip().tolist()
    lengths = np.zeros(n, dtype=np.int32)
    out = np.zeros((n, 52, 48), dtype=np.float32)
    out[:, :49, :12] = EMBED_49[20][:, None]
    out[:, :49, 12:14] = EMBED_49[21][:, None]

    for i, pep in enumerate(peps):
        L = len(pep)
        lengths[i] = L
        idxs = [AA_TO_IDX.get(c, 20) for c in pep]
        if L >= 6:
            out[i, :49, 0], out[i, :49, 1], out[i, :49, 2] = EMBED_49[idxs[0]], EMBED_49[idxs[1]], EMBED_49[idxs[2]]
            out[i, :49, 9], out[i, :49, 10], out[i, :49, 11] = EMBED_49[idxs[-3]], EMBED_49[idxs[-2]], EMBED_49[idxs[-1]]
            mid = idxs[3:-3]
            if 1 <= len(mid) <= 5:
                for j, m_i in enumerate(mid):
                    out[i, :49, 3 + j] = EMBED_49[m_i]
            elif len(mid) > 5:
                mid_emb = EMBED_49[np.array(mid, dtype=np.int32)]
                edges = np.linspace(0, len(mid), 6)
                for b_i in range(5):
                    s_i = int(np.floor(edges[b_i]))
                    e_i = max(s_i + 1, int(np.ceil(edges[b_i + 1])))
                    out[i, :49, 3 + b_i] = mid_emb[s_i:e_i].mean(axis=0)

    by_m = {}
    for i, m in enumerate(mhcs):
        by_m.setdefault(m, []).append(i)
    for m, rows in by_m.items():
        if m in allele_grv34:
            out[np.array(rows, dtype=np.int32), :49, 14:48] = allele_grv34[m].T[None, :, :]

    out[:, 49, 0:12] = 1.0
    out[:, 50, 12:14] = 1.0
    out[:, 51, 14:48] = 1.0

    excess = np.maximum(0, lengths - 11).astype(np.float32)
    ge11_cont = (lengths >= 11).astype(np.float32) * (1.0 + 0.65 * excess)
    pf9 = np.stack([
        out[:, 42, :12].mean(axis=1),
        out[:, 44, :12].mean(axis=1),
        (lengths == 8).astype(np.float32),
        (lengths == 9).astype(np.float32),
        (lengths == 10).astype(np.float32),
        ge11_cont,
        (lengths == 12).astype(np.float32) if has_long_training else np.zeros(n, dtype=np.float32),
        (lengths == 13).astype(np.float32) if has_long_training else np.zeros(n, dtype=np.float32),
        (lengths >= 14).astype(np.float32) if has_long_training else np.zeros(n, dtype=np.float32),
    ], axis=1)
    return out, pf9


def fit_flank_logodds_table(tr_sub_df: pd.DataFrame) -> dict:
    pos_l = np.ones((5, 21), dtype=np.float32); neg_l = np.ones((5, 21), dtype=np.float32)
    pos_r = np.ones((5, 21), dtype=np.float32); neg_r = np.ones((5, 21), dtype=np.float32)
    l_strs = tr_sub_df["left"].fillna("").astype(str).str.strip().str.upper().tolist()
    r_strs = tr_sub_df["right"].fillna("").astype(str).str.strip().str.upper().tolist()
    ys = tr_sub_df["label"].values.astype(int)
    for ls, rs, y in zip(l_strs, r_strs, ys):
        if not ls and not rs:
            continue
        ls_pad = ls[-5:].rjust(5, "X"); rs_pad = rs[:5].ljust(5, "X")
        for j in range(5):
            li = AA_TO_IDX.get(ls_pad[j], 20); ri = AA_TO_IDX.get(rs_pad[j], 20)
            if y == 1:
                pos_l[j, li] += 1.0; pos_r[j, ri] += 1.0
            else:
                neg_l[j, li] += 1.0; neg_r[j, ri] += 1.0
    lo_l = np.log((pos_l / pos_l.sum(axis=1, keepdims=True)) / (neg_l / neg_l.sum(axis=1, keepdims=True)))
    lo_r = np.log((pos_r / pos_r.sum(axis=1, keepdims=True)) / (neg_r / neg_r.sum(axis=1, keepdims=True)))
    return {"lo_l": lo_l, "lo_r": lo_r}


def encode_flank_bundle_v5(df: pd.DataFrame, fl_tab: dict) -> np.ndarray:
    n = len(df)
    fl_seq = np.broadcast_to(EMBED_29_FLANK[20][None, :, None], (n, 29, 10)).copy()
    fl_lo = np.zeros((n, 12), dtype=np.float32)
    if "left" in df.columns and "right" in df.columns:
        lo_l, lo_r = fl_tab["lo_l"], fl_tab["lo_r"]
        l_strs = df["left"].fillna("").astype(str).str.strip().str.upper().tolist()
        r_strs = df["right"].fillna("").astype(str).str.strip().str.upper().tolist()
        for i, (ls, rs) in enumerate(zip(l_strs, r_strs)):
            if not ls and not rs:
                continue
            lp = ls[-5:].rjust(5, "X"); rp = rs[:5].ljust(5, "X")
            idxs10 = [AA_TO_IDX.get(c, 20) for c in (lp + rp)]
            fl_seq[i] = EMBED_29_FLANK[np.array(idxs10, dtype=np.int32)].T
            for j in range(5):
                fl_lo[i, j] = lo_l[j, idxs10[j]]
                fl_lo[i, 5 + j] = lo_r[j, idxs10[5 + j]]
            fl_lo[i, 10] = fl_lo[i, :5].sum()
            fl_lo[i, 11] = fl_lo[i, 5:10].sum()
    return np.concatenate([fl_seq.reshape(n, 290), fl_lo], axis=1)


@torch.no_grad()
def predict_logits_batched(model, x_np, pf_np, fl_np, device, bs=4096) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_np), bs):
        bx = torch.from_numpy(x_np[i : i + bs]).to(device)
        bpf = torch.from_numpy(pf_np[i : i + bs]).to(device)
        bfl = torch.from_numpy(fl_np[i : i + bs]).to(device) if fl_np is not None else None
        outs.append(model(bx, bpf, bfl).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


PANEL_ALLELES = ["HLA-A11:01", "HLA-A24:02", "HLA-B40:01", "HLA-B58:01", "HLA-A33:03", "HLA-A02:01"]


def tier_subsets(df: pd.DataFrame) -> dict:
    """Index sets of the three decoy tiers for one set of test pairs (columns: mhc, pep, label).
    Standard: all pairs. Anchor-matched: all ligands and the decoys that share allele, length, P2 and the C-terminal
    residue with at least one ligand of the same allele. Rare-anchor: ligands whose P2 or C-terminal residue occurs
    in fewer than 6% of the ligands of that allele, and all decoys."""
    d = df[["mhc", "pep", "label"]].copy()
    d["L"] = d["pep"].str.len(); d["p2"] = d["pep"].str[1]; d["pc"] = d["pep"].str[-1]
    lig = d[d["label"] == 1]
    keys = set(zip(lig["mhc"], lig["L"], lig["p2"], lig["pc"]))
    matched = np.array([(a, l, x, y) in keys for a, l, x, y in zip(d["mhc"], d["L"], d["p2"], d["pc"])])
    n_all = lig.groupby("mhc")["mhc"].transform("size")
    f2 = dict(zip(zip(lig["mhc"], lig["p2"]), lig.groupby(["mhc", "p2"])["mhc"].transform("size") / n_all))
    fc = dict(zip(zip(lig["mhc"], lig["pc"]), lig.groupby(["mhc", "pc"])["mhc"].transform("size") / n_all))
    rare = np.array([
        (r.label == 1) and ((f2[(r.mhc, r.p2)] < 0.06) or (fc[(r.mhc, r.pc)] < 0.06)) for r in d.itertuples()
    ])
    is_lig = (d["label"] == 1).values
    return {
        "Standard": np.ones(len(d), dtype=bool),
        "Anchor-matched": is_lig | matched,
        "Rare-anchor": rare | ~is_lig,
    }


def print_tiers(test_df: pd.DataFrame, scores: np.ndarray, th: float) -> None:
    y = test_df["label"].values.astype(int)
    for panel_name, mask in (("Six-allele panel", test_df["mhc"].isin(PANEL_ALLELES).values), ("All 24 alleles", np.ones(len(test_df), dtype=bool))):
        sub = test_df[mask].reset_index(drop=True)
        for tier, sel in tier_subsets(sub).items():
            m = six_metrics(y[mask][sel], scores[mask][sel], th)
            print(f"{panel_name} | {tier} | ligands {int(y[mask][sel].sum())} | decoys {int((1 - y[mask][sel]).sum())} | {m}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate or train HLAGroove-MCNN+Gate v5.2 (pure uniform BCE).")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing baselines_el.csv (and common_hla_sequence.csv if present).")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights", "weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt"))
    parser.add_argument("--mode", choices=["eval", "train"], default="eval")
    parser.add_argument("--output", type=str, default="weights_retrained_5fold.pt", help="Where train mode saves its checkpoint (never the shipped file).")
    parser.add_argument("--predictions-out", type=str, default=None, help="Optional CSV for test-set scores.")
    args = parser.parse_args()

    set_all_seeds(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    here = os.path.dirname(os.path.abspath(__file__))
    imgt_df = pd.read_csv(os.path.join(here, "imgt_10286_groove34.csv"))
    gmap = {str(r["HLA"]).replace("*", "").strip(): str(r["HLA_sequence"]).strip() for _, r in imgt_df.iterrows()}
    c24_path = os.path.join(args.data_dir, "common_hla_sequence.csv")
    if os.path.exists(c24_path):
        for _, r in pd.read_csv(c24_path).iterrows():
            gmap[str(r["HLA"]).replace("*", "").strip()] = str(r["HLA_sequence"]).strip()

    allele_grv34 = {
        k: EMBED_49[np.array([AA_TO_IDX.get(c, 20) for c in s[:34].ljust(34, "X")], dtype=np.int32)]
        for k, s in gmap.items()
    }

    base_df = pd.read_csv(os.path.join(args.data_dir, "baselines_el.csv"))
    base_df["mhc_clean"] = base_df["mhc"].map(normalize_hla_name)
    base_df["pep"] = base_df["pep"].astype(str).str.strip().str.upper()

    parity = base_df["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    test_df = base_df[(parity == 1) & (base_df["no_overlap"] == 1)].reset_index(drop=True)
    train_df = base_df[parity == 0].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    uniq_prots = sorted(train_df["prot"].astype(str).unique())
    folds = train_df["prot"].astype(str).map({p: (i % 5) for i, p in enumerate(uniq_prots)}).values

    x_tr, pf_tr = encode_joint_tensors(train_df, allele_grv34, False)
    x_te, pf_te = encode_joint_tensors(test_df, allele_grv34, False)
    fl_tabs = [fit_flank_logodds_table(train_df[folds != f]) for f in range(5)]
    fl_tr_folds = [encode_flank_bundle_v5(train_df, fl_tabs[f]) for f in range(5)]
    fl_te_folds = [encode_flank_bundle_v5(test_df, fl_tabs[f]) for f in range(5)]
    y_tr = train_df["label"].values.astype(int)
    y_te = test_df["label"].values.astype(int)

    if args.mode == "eval":
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        states = ckpt["fold_states"] if isinstance(ckpt, dict) else ckpt
        oof_lg = np.zeros(len(train_df), dtype=np.float32)
        te_lgs = []
        for f in range(5):
            mdl = HLAGrooveMCNNv5(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10).to(device)
            mdl.load_state_dict(states[f])
            val_idx = np.where(folds == f)[0]
            oof_lg[val_idx] = predict_logits_batched(mdl, x_tr[val_idx], pf_tr[val_idx], fl_tr_folds[f][val_idx], device)
            te_lgs.append(predict_logits_batched(mdl, x_te, pf_te, fl_te_folds[f], device))
        oof_p = 1.0 / (1.0 + np.exp(-oof_lg))
        te_p = 1.0 / (1.0 + np.exp(-np.mean(te_lgs, axis=0)))
        th = opt_mcc_threshold(y_tr, oof_p)
        print("Threshold (max MCC on out-of-fold training scores):", round(float(th), 4))
        print_tiers(test_df, te_p, th)
        if args.predictions_out:
            pd.DataFrame({"mhc": test_df["mhc"], "pep": test_df["pep"], "label": y_te, "score": te_p}).to_csv(args.predictions_out, index=False)
    else:
        oof_lg = np.zeros(len(train_df), dtype=np.float32)
        te_lgs, states = [], []
        y_tr_f32 = y_tr.astype(np.float32)
        for f in range(5):
            set_all_seeds(SEED + f)
            val_idx = np.where(folds == f)[0]
            tr_idx = np.where(folds != f)[0]
            x_f = np.ascontiguousarray(x_tr[tr_idx])
            pf_f = np.ascontiguousarray(pf_tr[tr_idx])
            y_f = np.ascontiguousarray(y_tr_f32[tr_idx])
            fl_f = np.ascontiguousarray(fl_tr_folds[f][tr_idx])

            mdl = HLAGrooveMCNNv5(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10).to(device)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.2e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6)
            rng_f = np.random.default_rng(SEED * 100 + f)
            mdl.train()
            for _ in range(6):
                perm = rng_f.permutation(len(tr_idx))
                for s in range(0, len(tr_idx), 1024):
                    loc = perm[s : s + 1024]
                    opt.zero_grad(set_to_none=True)
                    logits = mdl(torch.from_numpy(x_f[loc]).to(device), torch.from_numpy(pf_f[loc]).to(device), torch.from_numpy(fl_f[loc]).to(device))
                    loss = F.binary_cross_entropy_with_logits(logits.float(), torch.from_numpy(y_f[loc]).to(device))
                    loss.backward()
                    opt.step()
                sched.step()
            oof_lg[val_idx] = predict_logits_batched(mdl, x_tr[val_idx], pf_tr[val_idx], fl_tr_folds[f][val_idx], device)
            te_lgs.append(predict_logits_batched(mdl, x_te, pf_te, fl_te_folds[f], device))
            states.append({k: v.cpu() for k, v in mdl.state_dict().items()})
        oof_p = 1.0 / (1.0 + np.exp(-oof_lg))
        te_p = 1.0 / (1.0 + np.exp(-np.mean(te_lgs, axis=0)))
        th = opt_mcc_threshold(y_tr, oof_p)
        torch.save(states, args.output)
        print("Saved retrained checkpoint to", args.output)
        print_tiers(test_df, te_p, th)
        if args.predictions_out:
            pd.DataFrame({"mhc": test_df["mhc"], "pep": test_df["pep"], "label": y_te, "score": te_p}).to_csv(args.predictions_out, index=False)
