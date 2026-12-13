#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation and training of HLAGroove-MCNN+Gate (v5.2).

Usage: python reproduce_hlagroove_mcnn_v5_2.py --data-dir DIR --mode eval|train   (DIR holds baselines_el.csv)
Split: source-protein parity; even = training pool (124,713 pairs), odd with no_overlap = 1 = test set (99,308 pairs).
eval loads the shipped fold checkpoints; train trains five folds (seed 42, unweighted BCE) and saves a new checkpoint to --output.
Not computed here: controls, homology purge, bootstrap, reference tools, external sets, five-seed runs, ablations.
"""
import argparse
import collections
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
N_FOLDS = 5
MODEL_SETTINGS = dict(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10)
DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights",
                                  "weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt")

# Layout of the input tensor x of shape (n, 52, 48): 49 embedding channels plus 3 region channels,
# and 48 positions = 12 peptide slots, 2 separators, 34 groove residues.
N_EMBED = 49
N_CHANNELS = 52
N_POSITIONS = 48
PEPTIDE = slice(0, 12)
SEPARATORS = slice(12, 14)
GROOVE = slice(14, 48)

# Seven residue properties per amino acid (columns 0-6, not named in this file); standardised below over the 20 amino acids.
AA_PHYSICO = {
    "A": [1.8, 88.6, 0.0, 0.0, 0.0, 1.42, 0.83],
    "C": [2.5, 108.5, 0.0, 0.0, 0.0, 0.70, 1.19],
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

PHYS_MAT = np.zeros((22, 7), dtype=np.float32)   # rows 0-19: amino acids, 20: padding, 21: separator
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

# Residue embedding, 49 values per row: one-hot (22) + scaled BLOSUM62 row (20) + standardised properties (7)
EMBED_49 = np.zeros((22, 49), dtype=np.float32)
for _i in range(22):
    EMBED_49[_i, _i] = 1.0
EMBED_49[:20, 22:42] = BLOSUM62_RAW
EMBED_49[:, 42:49] = PHYS_MAT
EMBED_29_FLANK = np.concatenate([EMBED_49[:, :22], EMBED_49[:, 42:49]], axis=1)   # one-hot + properties, for the flanks

PANEL_ALLELES = ["HLA-A11:01", "HLA-A24:02", "HLA-B40:01", "HLA-B58:01", "HLA-A33:03", "HLA-A02:01"]


def set_all_seeds(s: int = SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def normalize_hla_name(raw_mhc: str) -> str:
    """Bring allele names such as HLA-A*02:01, A0201 or A02:01:01 to the form HLA-A02:01."""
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
    """Score threshold with the highest MCC, searched over 160 quantiles between 0.50 and 0.995."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.50, 0.995, 160)))
    best_th, best_m = float(np.median(scores)), -1.0
    for th in candidates:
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
    """Encode peptide-allele pairs as x (n, 52, 48) and the peptide features pf9 (n, 9).

    Peptide slots: the first three and last three residues keep their own slot (0-2 and 9-11); the residues
    between them fill slots 3-7 one by one, or are averaged into five bins when there are more than five.
    """
    n = len(df)
    peptides = df["pep"].astype(str).str.strip().str.upper().tolist()
    alleles = df["mhc_clean"].astype(str).str.strip().tolist()
    lengths = np.zeros(n, dtype=np.int32)
    x = np.zeros((n, N_CHANNELS, N_POSITIONS), dtype=np.float32)
    x[:, :N_EMBED, PEPTIDE] = EMBED_49[20][:, None]      # empty slots start as padding
    x[:, :N_EMBED, SEPARATORS] = EMBED_49[21][:, None]

    for i, peptide in enumerate(peptides):
        length = len(peptide)
        lengths[i] = length
        idxs = [AA_TO_IDX.get(c, 20) for c in peptide]
        if length < 6:
            continue
        for slot, residue in ((0, idxs[0]), (1, idxs[1]), (2, idxs[2]), (9, idxs[-3]), (10, idxs[-2]), (11, idxs[-1])):
            x[i, :N_EMBED, slot] = EMBED_49[residue]
        middle = idxs[3:-3]
        if 1 <= len(middle) <= 5:
            for j, residue in enumerate(middle):
                x[i, :N_EMBED, 3 + j] = EMBED_49[residue]
        elif len(middle) > 5:
            middle_emb = EMBED_49[np.array(middle, dtype=np.int32)]
            edges = np.linspace(0, len(middle), 6)
            for b in range(5):
                start = int(np.floor(edges[b]))
                stop = max(start + 1, int(np.ceil(edges[b + 1])))
                x[i, :N_EMBED, 3 + b] = middle_emb[start:stop].mean(axis=0)

    # Groove residues of each allele, written into the groove positions
    rows_by_allele = {}
    for i, allele in enumerate(alleles):
        rows_by_allele.setdefault(allele, []).append(i)
    for allele, rows in rows_by_allele.items():
        if allele in allele_grv34:
            x[np.array(rows, dtype=np.int32), :N_EMBED, GROOVE] = allele_grv34[allele].T[None, :, :]

    # Region channels: peptide, separators, groove
    x[:, 49, PEPTIDE] = 1.0
    x[:, 50, SEPARATORS] = 1.0
    x[:, 51, GROOVE] = 1.0

    # Peptide features: two property means, length indicators (8, 9, 10, 11 or longer, plus 12, 13, 14+ when used)
    excess = np.maximum(0, lengths - 11).astype(np.float32)
    ge11_cont = (lengths >= 11).astype(np.float32) * (1.0 + 0.65 * excess)
    unused = np.zeros(n, dtype=np.float32)
    pf9 = np.stack([
        x[:, 42, PEPTIDE].mean(axis=1),
        x[:, 44, PEPTIDE].mean(axis=1),
        (lengths == 8).astype(np.float32),
        (lengths == 9).astype(np.float32),
        (lengths == 10).astype(np.float32),
        ge11_cont,
        (lengths == 12).astype(np.float32) if has_long_training else unused,
        (lengths == 13).astype(np.float32) if has_long_training else unused,
        (lengths >= 14).astype(np.float32) if has_long_training else unused,
    ], axis=1)
    return x, pf9


def _flank_strings(df: pd.DataFrame):
    left = df["left"].fillna("").astype(str).str.strip().str.upper().tolist()
    right = df["right"].fillna("").astype(str).str.strip().str.upper().tolist()
    return left, right


def fit_flank_logodds_table(tr_sub_df: pd.DataFrame) -> dict:
    """Log-odds (ligand vs decoy) of each residue at each of the 5 left and 5 right flank positions."""
    pos_l = np.ones((5, 21), dtype=np.float32)
    neg_l = np.ones((5, 21), dtype=np.float32)
    pos_r = np.ones((5, 21), dtype=np.float32)
    neg_r = np.ones((5, 21), dtype=np.float32)
    lefts, rights = _flank_strings(tr_sub_df)
    labels = tr_sub_df["label"].values.astype(int)
    for left, right, label in zip(lefts, rights, labels):
        if not left and not right:
            continue
        left_pad = left[-5:].rjust(5, "X")
        right_pad = right[:5].ljust(5, "X")
        for j in range(5):
            li = AA_TO_IDX.get(left_pad[j], 20)
            ri = AA_TO_IDX.get(right_pad[j], 20)
            if label == 1:
                pos_l[j, li] += 1.0
                pos_r[j, ri] += 1.0
            else:
                neg_l[j, li] += 1.0
                neg_r[j, ri] += 1.0
    lo_l = np.log((pos_l / pos_l.sum(axis=1, keepdims=True)) / (neg_l / neg_l.sum(axis=1, keepdims=True)))
    lo_r = np.log((pos_r / pos_r.sum(axis=1, keepdims=True)) / (neg_r / neg_r.sum(axis=1, keepdims=True)))
    return {"lo_l": lo_l, "lo_r": lo_r}


def encode_flank_bundle_v5(df: pd.DataFrame, fl_tab: dict) -> np.ndarray:
    """Flank input of the gate: 29 x 10 residue features (290 values) followed by 12 log-odds values."""
    n = len(df)
    fl_seq = np.broadcast_to(EMBED_29_FLANK[20][None, :, None], (n, 29, 10)).copy()
    fl_lo = np.zeros((n, 12), dtype=np.float32)
    if "left" in df.columns and "right" in df.columns:
        lo_l, lo_r = fl_tab["lo_l"], fl_tab["lo_r"]
        lefts, rights = _flank_strings(df)
        for i, (left, right) in enumerate(zip(lefts, rights)):
            if not left and not right:
                continue
            left_pad = left[-5:].rjust(5, "X")
            right_pad = right[:5].ljust(5, "X")
            idxs10 = [AA_TO_IDX.get(c, 20) for c in (left_pad + right_pad)]
            fl_seq[i] = EMBED_29_FLANK[np.array(idxs10, dtype=np.int32)].T
            for j in range(5):
                fl_lo[i, j] = lo_l[j, idxs10[j]]
                fl_lo[i, 5 + j] = lo_r[j, idxs10[5 + j]]
            fl_lo[i, 10] = fl_lo[i, :5].sum()      # total left log-odds
            fl_lo[i, 11] = fl_lo[i, 5:10].sum()    # total right log-odds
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


def tier_subsets(df: pd.DataFrame) -> dict:
    """Boolean masks of the three decoy tiers for one set of test pairs (columns: mhc, pep, label).

    Standard: all pairs. Anchor-matched: all ligands and the decoys that share allele, length, P2 and the C-terminal
    residue with at least one ligand of the same allele. Rare-anchor: ligands whose P2 or C-terminal residue occurs
    in fewer than 6% of the ligands of that allele, and all decoys.
    """
    d = df[["mhc", "pep", "label"]].copy()
    d["L"] = d["pep"].str.len()
    d["p2"] = d["pep"].str[1]
    d["pc"] = d["pep"].str[-1]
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
    panels = (("Six-allele panel", test_df["mhc"].isin(PANEL_ALLELES).values), ("All 24 alleles", np.ones(len(test_df), dtype=bool)))
    for panel_name, mask in panels:
        sub = test_df[mask].reset_index(drop=True)
        for tier, sel in tier_subsets(sub).items():
            m = six_metrics(y[mask][sel], scores[mask][sel], th)
            print(f"{panel_name} | {tier} | ligands {int(y[mask][sel].sum())} | decoys {int((1 - y[mask][sel]).sum())} | {m}")


# ---------------------------------------------------------------------------------------------
# Command-line workflow
# ---------------------------------------------------------------------------------------------

Inputs = collections.namedtuple("Inputs", "x_train pf_train x_test pf_test flank_train flank_test y_train y_test")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_groove_embeddings(data_dir):
    """Embedding of the 34 groove residues of every allele (IMGT table, then common_hla_sequence.csv if present)."""
    here = os.path.dirname(os.path.abspath(__file__))
    imgt_df = pd.read_csv(os.path.join(here, "imgt_10286_groove34.csv"))
    sequences = {str(r["HLA"]).replace("*", "").strip(): str(r["HLA_sequence"]).strip() for _, r in imgt_df.iterrows()}
    common_path = os.path.join(data_dir, "common_hla_sequence.csv")
    if os.path.exists(common_path):
        for _, r in pd.read_csv(common_path).iterrows():
            sequences[str(r["HLA"]).replace("*", "").strip()] = str(r["HLA_sequence"]).strip()
    return {
        allele: EMBED_49[np.array([AA_TO_IDX.get(c, 20) for c in seq[:34].ljust(34, "X")], dtype=np.int32)]
        for allele, seq in sequences.items()
    }


def load_benchmark(data_dir):
    """Return (training pool, test set, fold of each training row). Folds are protein-disjoint."""
    base_df = pd.read_csv(os.path.join(data_dir, "baselines_el.csv"))
    base_df["mhc_clean"] = base_df["mhc"].map(normalize_hla_name)
    base_df["pep"] = base_df["pep"].astype(str).str.strip().str.upper()
    parity = base_df["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    test_df = base_df[(parity == 1) & (base_df["no_overlap"] == 1)].reset_index(drop=True)
    train_df = base_df[parity == 0].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    proteins = sorted(train_df["prot"].astype(str).unique())
    fold_of = {p: (i % N_FOLDS) for i, p in enumerate(proteins)}
    folds = train_df["prot"].astype(str).map(fold_of).values
    return train_df, test_df, folds


def build_inputs(train_df, test_df, folds, allele_grv34):
    x_tr, pf_tr = encode_joint_tensors(train_df, allele_grv34, False)
    x_te, pf_te = encode_joint_tensors(test_df, allele_grv34, False)
    flank_tables = [fit_flank_logodds_table(train_df[folds != f]) for f in range(N_FOLDS)]
    flank_train = [encode_flank_bundle_v5(train_df, flank_tables[f]) for f in range(N_FOLDS)]
    flank_test = [encode_flank_bundle_v5(test_df, flank_tables[f]) for f in range(N_FOLDS)]
    y_tr = train_df["label"].values.astype(int)
    y_te = test_df["label"].values.astype(int)
    return Inputs(x_tr, pf_tr, x_te, pf_te, flank_train, flank_test, y_tr, y_te)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def evaluate_checkpoint(checkpoint_path, inputs, folds, device):
    """Score the training pool out of fold and the test set with the five fold models.

    Returns (out-of-fold logits, list of test logits per fold).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    states = ckpt["fold_states"] if isinstance(ckpt, dict) else ckpt
    oof_logits = np.zeros(len(inputs.y_train), dtype=np.float32)
    test_logits = []
    for f in range(N_FOLDS):
        model = HLAGrooveMCNNv5(**MODEL_SETTINGS).to(device)
        model.load_state_dict(states[f])
        val_idx = np.where(folds == f)[0]
        oof_logits[val_idx] = predict_logits_batched(
            model, inputs.x_train[val_idx], inputs.pf_train[val_idx], inputs.flank_train[f][val_idx], device)
        test_logits.append(predict_logits_batched(model, inputs.x_test, inputs.pf_test, inputs.flank_test[f], device))
    return oof_logits, test_logits


def train_folds(inputs, folds, device):
    """Train the five fold models (AdamW, cosine schedule, 6 epochs, batch 1,024, unweighted BCE).

    Returns (out-of-fold logits, list of test logits per fold, list of state dicts).
    """
    oof_logits = np.zeros(len(inputs.y_train), dtype=np.float32)
    test_logits, states = [], []
    y_train_f32 = inputs.y_train.astype(np.float32)
    for f in range(N_FOLDS):
        set_all_seeds(SEED + f)
        val_idx = np.where(folds == f)[0]
        train_idx = np.where(folds != f)[0]
        x_f = np.ascontiguousarray(inputs.x_train[train_idx])
        pf_f = np.ascontiguousarray(inputs.pf_train[train_idx])
        y_f = np.ascontiguousarray(y_train_f32[train_idx])
        flank_f = np.ascontiguousarray(inputs.flank_train[f][train_idx])

        model = HLAGrooveMCNNv5(**MODEL_SETTINGS).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6)
        batch_rng = np.random.default_rng(SEED * 100 + f)
        model.train()
        for _ in range(6):
            order = batch_rng.permutation(len(train_idx))
            for start in range(0, len(train_idx), 1024):
                batch = order[start : start + 1024]
                optimizer.zero_grad(set_to_none=True)
                logits = model(torch.from_numpy(x_f[batch]).to(device), torch.from_numpy(pf_f[batch]).to(device),
                               torch.from_numpy(flank_f[batch]).to(device))
                loss = F.binary_cross_entropy_with_logits(logits.float(), torch.from_numpy(y_f[batch]).to(device))
                loss.backward()
                optimizer.step()
            scheduler.step()
        oof_logits[val_idx] = predict_logits_batched(
            model, inputs.x_train[val_idx], inputs.pf_train[val_idx], inputs.flank_train[f][val_idx], device)
        test_logits.append(predict_logits_batched(model, inputs.x_test, inputs.pf_test, inputs.flank_test[f], device))
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
    return oof_logits, test_logits, states


def main():
    parser = argparse.ArgumentParser(description="Evaluate or train HLAGroove-MCNN+Gate v5.2 (pure uniform BCE).")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing baselines_el.csv (and common_hla_sequence.csv if present).")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mode", choices=["eval", "train"], default="eval")
    parser.add_argument("--output", type=str, default="weights_retrained_5fold.pt", help="Where train mode saves its checkpoint (never the shipped file).")
    parser.add_argument("--predictions-out", type=str, default=None, help="Optional CSV for test-set scores.")
    args = parser.parse_args()

    set_all_seeds(SEED)
    device = pick_device()
    allele_grv34 = load_groove_embeddings(args.data_dir)
    train_df, test_df, folds = load_benchmark(args.data_dir)
    inputs = build_inputs(train_df, test_df, folds, allele_grv34)

    if args.mode == "eval":
        oof_logits, test_logits = evaluate_checkpoint(args.checkpoint, inputs, folds, device)
    else:
        oof_logits, test_logits, states = train_folds(inputs, folds, device)

    threshold = opt_mcc_threshold(inputs.y_train, sigmoid(oof_logits))
    test_scores = sigmoid(np.mean(test_logits, axis=0))
    if args.mode == "eval":
        print("Threshold (max MCC on out-of-fold training scores):", round(float(threshold), 4))
    else:
        torch.save(states, args.output)
        print("Saved retrained checkpoint to", args.output)
    print_tiers(test_df, test_scores, threshold)
    if args.predictions_out:
        pd.DataFrame({"mhc": test_df["mhc"], "pep": test_df["pep"], "label": inputs.y_test, "score": test_scores}).to_csv(
            args.predictions_out, index=False)


if __name__ == "__main__":
    main()
