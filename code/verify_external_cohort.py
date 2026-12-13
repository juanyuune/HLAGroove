#!/usr/bin/env python3
"""Scores one external cohort CSV with the shipped checkpoint and prints n, ligands, AUROC, AUPRC, sensitivity, specificity, accuracy and MCC.
Input: --cohort-file, a CSV with columns mhc (HLA-A*02:01 or HLA-A02:01), pep, label (1 = ligand, 0 = decoy); optional left and right (5-residue flanks).
Without flanks the gate receives empty flanks, so supply them when the cohort has them. The threshold is the MCC-maximising one on the training pool.
Also prints the same statistics for alleles absent from the training pool, if any. For per-row scores (bootstrap intervals) use code/score_external_hlagroove.py.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reproduce_hlagroove_mcnn_v5_2 as R  # noqa: E402

N_FOLDS = 5
MODEL_SETTINGS = dict(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10)
CODE_DIR = R.__file__.rsplit("/", 1)[0]
CHECKPOINT = CODE_DIR + "/../weights/weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt"
DEVICE = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate one external cohort with HLAGroove-MCNN+Gate.")
    parser.add_argument("--data-dir", required=True, help="Directory with baselines_el.csv and common_hla_sequence.csv.")
    parser.add_argument("--cohort-file", required=True)
    return parser.parse_args()


def load_groove_embeddings(data_dir):
    """Embedding of the 34 groove residues of every allele (IMGT table, then common_hla_sequence.csv)."""
    sequences = {}
    imgt = pd.read_csv(CODE_DIR + "/imgt_10286_groove34.csv")
    for row in imgt.itertuples():
        sequences[str(row.HLA).replace("*", "").strip()] = str(row.HLA_sequence).strip()
    for row in pd.read_csv(data_dir + "/common_hla_sequence.csv").itertuples():
        sequences[str(row.HLA).replace("*", "").strip()] = str(row.HLA_sequence).strip()
    return {
        allele: R.EMBED_49[np.array([R.AA_TO_IDX.get(c, 20) for c in seq[:34].ljust(34, "X")], dtype=np.int32)]
        for allele, seq in sequences.items()
    }


def load_training_pool(data_dir):
    """Training pool (source-protein parity even) and the protein-disjoint fold of each row."""
    base = pd.read_csv(data_dir + "/baselines_el.csv")
    base["mhc_clean"] = base["mhc"].map(R.normalize_hla_name)
    base["pep"] = base["pep"].astype(str).str.strip().str.upper()
    parity = base["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    train = base[parity == 0].sample(frac=1.0, random_state=R.SEED).reset_index(drop=True)
    proteins = sorted(train["prot"].astype(str).unique())
    folds = train["prot"].astype(str).map({p: i % N_FOLDS for i, p in enumerate(proteins)}).values
    return train, folds


def load_fold_models():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    states = checkpoint["fold_states"] if isinstance(checkpoint, dict) else checkpoint
    models = []
    for f in range(N_FOLDS):
        model = R.HLAGrooveMCNNv5(**MODEL_SETTINGS)
        model.load_state_dict(states[f])
        models.append(model)
    return models


def mccmax_threshold(models, train, folds, flank_tables, x_train, pf_train):
    """Score each training row with the model that did not see its fold, then take the threshold with the highest MCC."""
    oof = np.zeros(len(train), dtype=np.float32)
    for f in range(N_FOLDS):
        val = np.where(folds == f)[0]
        flank = R.encode_flank_bundle_v5(train.iloc[val], flank_tables[f])
        oof[val] = R.predict_logits_batched(models[f], x_train[val], pf_train[val], flank, DEVICE)
    return R.opt_mcc_threshold(train["label"].values.astype(int), 1 / (1 + np.exp(-oof)))


def score_cohort(df, models, flank_tables, grooves):
    """Mean of the five fold logits, as a probability."""
    df = df.copy()
    df["mhc_clean"] = df["mhc"].map(R.normalize_hla_name)
    df["pep"] = df["pep"].astype(str).str.strip().str.upper()
    x, pf = R.encode_joint_tensors(df, grooves, False)
    logits = [
        R.predict_logits_batched(models[f], x, pf, R.encode_flank_bundle_v5(df, flank_tables[f]), DEVICE)
        for f in range(N_FOLDS)
    ]
    return 1 / (1 + np.exp(-np.mean(logits, axis=0)))


def report(name, cohort, threshold, models, flank_tables, grooves):
    y = cohort["label"].astype(int).values
    scores = score_cohort(cohort, models, flank_tables, grooves)
    called = scores >= threshold
    print(name, "n", len(cohort), "pos", int(y.sum()),
          "AUROC", round(roc_auc_score(y, scores), 4),
          "AUPRC", round(average_precision_score(y, scores), 4),
          "sens", round(called[y == 1].mean(), 4),
          "spec", round((~called)[y == 0].mean(), 4),
          "acc", round((called == y).mean(), 4),
          "mcc", round(matthews_corrcoef(y, called), 4))


def main():
    args = parse_args()
    grooves = load_groove_embeddings(args.data_dir)
    train, folds = load_training_pool(args.data_dir)
    flank_tables = [R.fit_flank_logodds_table(train[folds != f]) for f in range(N_FOLDS)]
    x_train, pf_train = R.encode_joint_tensors(train, grooves, False)
    models = load_fold_models()
    threshold = mccmax_threshold(models, train, folds, flank_tables, x_train, pf_train)
    print("thr", threshold)

    cohort = pd.read_csv(args.cohort_file)
    for col in ("left", "right"):
        if col not in cohort.columns:
            cohort[col] = ""
    cohort["mhc"] = cohort["mhc"].astype(str)
    cohort["mhc_clean"] = cohort["mhc"].map(R.normalize_hla_name)
    report("all", cohort, threshold, models, flank_tables, grooves)

    unseen = cohort[~cohort["mhc_clean"].isin(set(train["mhc_clean"]))]
    if len(unseen) and unseen["label"].nunique() == 2:
        report("alleles absent from training", unseen, threshold, models, flank_tables, grooves)


if __name__ == "__main__":
    main()
