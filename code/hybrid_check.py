"""Hybrid of HLAGroove-MCNN+Gate and MUNIS (Table S4, row 'Hybrid'): logit blend alpha*MUNIS + (1-alpha)*HLAGroove.
Alpha is chosen on the out-of-fold anchor-matched tier of the training pool (grid 0.1-0.9, step 0.05), then applied to the test set.
Out-of-fold scores come from the five shipped fold checkpoints (folds as in retrain_low_memory.py).
Usage: python code/hybrid_check.py --data-dir DIR   (DIR holds baselines_el.csv, common_hla_sequence.csv, munis_el.csv)"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)
import reproduce_hlagroove_mcnn_v5_2 as repro  # noqa: E402

DEFAULT_CHECKPOINT = os.path.join(CODE_DIR, "..", "weights", "weights_v5_2_hlagroove_mcnn_gate_uniform_5fold.pt")
N_FOLDS = 5
ALPHA_GRID = np.linspace(0.1, 0.9, 17)
MODEL_SETTINGS = dict(kernels=(2, 6, 12, 24, 32), use_se=True, use_contact=True, use_flank_gate=True, groove_drop_p=0.10)


def allele_name(raw):
    return str(raw).replace("*", "").strip()


def groove_embeddings(data_dir):
    """Embedding of the 34 groove residues for every allele (IMGT table, then common_hla_sequence.csv)."""
    sequences = {}
    imgt = pd.read_csv(os.path.join(CODE_DIR, "imgt_10286_groove34.csv"))
    for row in imgt.itertuples():
        sequences[allele_name(row.HLA)] = str(row.HLA_sequence).strip()
    for row in pd.read_csv(os.path.join(data_dir, "common_hla_sequence.csv")).itertuples():
        sequences[allele_name(row.HLA)] = str(row.HLA_sequence).strip()
    return {
        allele: repro.EMBED_49[np.array([repro.AA_TO_IDX.get(c, 20) for c in seq[:34].ljust(34, "X")], dtype=np.int32)]
        for allele, seq in sequences.items()
    }


def clean_table(table):
    table["mhc_clean"] = table["mhc"].map(repro.normalize_hla_name)
    table["pep"] = table["pep"].astype(str).str.strip().str.upper()
    return table


def load_benchmark(data_dir):
    """Benchmark pairs with the MUNIS score attached; returns (training pool, test set)."""
    bench = clean_table(pd.read_csv(os.path.join(data_dir, "baselines_el.csv")))
    munis = clean_table(pd.read_csv(os.path.join(data_dir, "munis_el.csv")))
    munis = munis.drop_duplicates(["mhc_clean", "pep"])[["mhc_clean", "pep", "score"]].rename(columns={"score": "munis"})
    bench = bench.merge(munis, on=["mhc_clean", "pep"], how="left")
    parity = bench["prot"].apply(lambda name: sum(ord(c) for c in str(name)) % 2)
    test = bench[(parity == 1) & (bench["no_overlap"] == 1)].reset_index(drop=True)
    train = bench[parity == 0].sample(frac=1.0, random_state=repro.SEED).reset_index(drop=True)
    return train, test


def assign_folds(train):
    """Protein-disjoint folds: sorted source proteins are dealt out round-robin."""
    proteins = sorted(train["prot"].astype(str).unique())
    fold_of = {protein: i % N_FOLDS for i, protein in enumerate(proteins)}
    return train["prot"].astype(str).map(fold_of).values


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def hlagroove_logits(train, test, folds, grooves, checkpoint):
    """Out-of-fold logits for the training pool, and the per-fold logits for the test set."""
    x_train, pf_train = repro.encode_joint_tensors(train, grooves, False)
    x_test, pf_test = repro.encode_joint_tensors(test, grooves, False)
    states = torch.load(checkpoint, map_location="cpu")
    print("folds in checkpoint", len(states), flush=True)
    device = torch.device("cpu")

    out_of_fold = np.zeros(len(train), dtype=np.float64)
    test_logits = []
    for fold in range(N_FOLDS):
        flank_table = repro.fit_flank_logodds_table(train[folds != fold])
        held_out = np.where(folds == fold)[0]
        model = repro.HLAGrooveMCNNv5(**MODEL_SETTINGS)
        model.load_state_dict(states[fold])
        model.eval()
        flank_held_out = repro.encode_flank_bundle_v5(train.iloc[held_out], flank_table)
        out_of_fold[held_out] = repro.predict_logits_batched(model, x_train[held_out], pf_train[held_out], flank_held_out, device)
        flank_test = repro.encode_flank_bundle_v5(test, flank_table)
        test_logits.append(repro.predict_logits_batched(model, x_test, pf_test, flank_test, device))
        print("fold", fold, flush=True)
    return out_of_fold, test_logits


def choose_alpha(y_train, munis_train, hlagroove_oof, anchor_matched):
    """Blend weight with the highest out-of-fold AUROC on the anchor-matched tier."""
    best_alpha, best_auroc = 0.5, 0.0
    for alpha in ALPHA_GRID:
        blend = alpha * munis_train[anchor_matched] + (1 - alpha) * hlagroove_oof[anchor_matched]
        auroc = roc_auc_score(y_train[anchor_matched], blend)
        if auroc > best_auroc:
            best_alpha, best_auroc = float(alpha), float(auroc)
    return best_alpha, best_auroc


def print_test_results(test, y_test, scores_by_name):
    panels = (
        ("Six-allele panel", test["mhc"].isin(repro.PANEL_ALLELES).values),
        ("All 24 alleles", np.ones(len(test), dtype=bool)),
    )
    for name, scores in scores_by_name:
        for panel, mask in panels:
            tiers = repro.tier_subsets(test[mask].reset_index(drop=True))
            matched = tiers["Anchor-matched"]
            standard_auroc = roc_auc_score(y_test[mask], scores[mask])
            matched_auroc = roc_auc_score(y_test[mask][matched], scores[mask][matched])
            print(f"{name:15s} {panel:16s} Standard {standard_auroc:.4f}  Anchor-matched {matched_auroc:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    grooves = groove_embeddings(args.data_dir)
    train, test = load_benchmark(args.data_dir)
    print("MUNIS score missing: train", int(train["munis"].isna().sum()), "test", int(test["munis"].isna().sum()), flush=True)
    folds = assign_folds(train)

    out_of_fold, test_logits = hlagroove_logits(train, test, folds, grooves, args.checkpoint)
    y_train = train["label"].values.astype(int)
    y_test = test["label"].values.astype(int)
    print("OOF AUROC of HLAGroove on the training pool:", round(roc_auc_score(y_train, out_of_fold), 4))

    # Missing MUNIS scores are filled with 0.5 (logit 0) before blending
    munis_train = logit(train["munis"].fillna(0.5).values)
    munis_test = logit(test["munis"].fillna(0.5).values)
    hlagroove_test = np.mean(test_logits, axis=0)

    anchor_matched = repro.tier_subsets(train)["Anchor-matched"]
    alpha, oof_auroc = choose_alpha(y_train, munis_train, out_of_fold, anchor_matched)
    print("alpha", round(alpha, 2), "OOF anchor-matched AUROC", round(oof_auroc, 4))

    hybrid_test = alpha * munis_test + (1 - alpha) * hlagroove_test
    print_test_results(test, y_test, (("HLAGroove+Gate", hlagroove_test), ("MUNIS", munis_test), ("Hybrid", hybrid_test)))


if __name__ == "__main__":
    main()
