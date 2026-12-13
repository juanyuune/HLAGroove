"""Anchor-only baseline (Tables 2 and S8): per-allele log-ratio weights for P2 and the last residue only.

Usage: python anchor_only_baseline.py --data-dir /path/to/dir_with_baselines_el.csv
Expected AUROC (Standard / Anchor-matched): panel 0.9419 / 0.7752, all 24 alleles 0.9423 / 0.7735.
The tables differ by 0.0001 on the Standard tier (tie handling).
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
OTHER = len(AMINO_ACIDS)  # index 20: any residue that is not one of the 20 amino acids

SIX_ALLELE_PANEL = ["HLA-A11:01", "HLA-A24:02", "HLA-B40:01", "HLA-B58:01", "HLA-A33:03", "HLA-A02:01"]

P2, P_OMEGA = 1, -1  # positions in the peptide string
MIN_LENGTH = 6       # shorter training peptides are skipped
PSEUDOCOUNT = 1.0
FREQ_OFFSET = 1e-4


def residue_index(peptide, position):
    return AA_INDEX.get(peptide[position], OTHER)


def fit_log_ratios(train):
    """Return {allele: 2 x 21 array of log(ligand freq / decoy freq)}; row 0 is P2, row 1 is P-omega.

    Counts start at 1 over the 20 amino acids plus 'other'. Peptides of an absent allele score 0 later.
    """
    log_ratios = {}
    for allele, group in train.groupby("mhc_clean"):
        ligand_counts = np.full((2, OTHER + 1), PSEUDOCOUNT)
        decoy_counts = np.full((2, OTHER + 1), PSEUDOCOUNT)
        for peptide, label in zip(group.pep, group.label):
            if len(peptide) < MIN_LENGTH:
                continue
            counts = ligand_counts if label == 1 else decoy_counts
            counts[0, residue_index(peptide, P2)] += 1
            counts[1, residue_index(peptide, P_OMEGA)] += 1
        ligand_freq = ligand_counts / ligand_counts.sum(axis=1, keepdims=True)
        decoy_freq = decoy_counts / decoy_counts.sum(axis=1, keepdims=True)
        log_ratios[allele] = np.log((ligand_freq + FREQ_OFFSET) / (decoy_freq + FREQ_OFFSET))
    return log_ratios


def score_peptides(test, log_ratios):
    scores = []
    for allele, peptide in zip(test.mhc_clean, test.pep):
        if allele not in log_ratios:
            scores.append(0.0)
        else:
            table = log_ratios[allele]
            scores.append(table[0, residue_index(peptide, P2)] + table[1, residue_index(peptide, P_OMEGA)])
    return scores


def load_split(data_dir):
    """Training pool = even source-protein parity; test = odd parity with no_overlap == 1."""
    data = pd.read_csv(os.path.join(data_dir, "baselines_el.csv"))
    data["pep"] = data.pep.astype(str).str.strip().str.upper()
    data["mhc_clean"] = data.mhc.astype(str).str.replace("*", "", regex=False).str.strip()
    parity = data.prot.astype(str).apply(lambda name: sum(map(ord, name)) % 2)
    train = data[parity == 0]
    test = data[(parity == 1) & (data.no_overlap == 1)].reset_index(drop=True)
    return train, test


def anchor_matched(subset):
    """Keep all ligands, and the decoys that share allele, length, P2 and P-omega with a ligand."""
    ligand_keys = set(subset.loc[subset.label == 1, "anchor_key"])
    return subset[(subset.label == 1) | subset.anchor_key.isin(ligand_keys)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    train, test = load_split(args.data_dir)
    test["score"] = score_peptides(test, fit_log_ratios(train))
    test["length"] = test.pep.str.len()
    test["anchor_key"] = list(zip(test.mhc_clean, test.length, test.pep.str[P2], test.pep.str[P_OMEGA]))

    panels = [
        ("Six-allele panel", test.mhc_clean.isin(SIX_ALLELE_PANEL)),
        ("All 24 alleles", pd.Series(True, index=test.index)),
    ]
    for name, selected in panels:
        standard = test[selected]
        matched = anchor_matched(standard)
        print(f"{name}: Standard AUROC {roc_auc_score(standard.label, standard.score):.4f} | "
              f"Anchor-matched AUROC {roc_auc_score(matched.label, matched.score):.4f} "
              f"(ligands {int(matched.label.sum())}, decoys {int((1 - matched.label).sum())})")


if __name__ == "__main__":
    main()
