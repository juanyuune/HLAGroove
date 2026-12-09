"""Anchor-only baseline (Table 2, S8): an allele-specific position weight matrix over P2 and the C-terminal residue (P-omega).

Construction: for each allele, residue counts at P2 and P-omega are collected separately for ligands and for decoys of the
training pool (add-one pseudocount over 21 symbols: 20 amino acids and 'other'); each position gets the log-ratio of the ligand
frequency to the decoy frequency (a further 1e-4 is added to both frequencies); a peptide scores the sum of the two log-ratios.
Peptides of an allele absent from the training pool score 0. Only P2 and P-omega are used, so the model cannot see the groove,
the length or any other position.

Output: AUROC on the Standard and Anchor-matched tiers of the six-allele panel and of all 24 alleles.
Expected: panel 0.9419 / 0.7752 and all 24 alleles 0.9423 / 0.7735. The tables give 0.9420 / 0.7752 and 0.9424 / 0.7735, so the Standard tier differs by 0.0001 (tie handling) and the Anchor-matched tier agrees to four decimals.
Usage: python anchor_only_baseline.py --data-dir /path/to/dir_with_baselines_el.csv
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AA = {a: i for i, a in enumerate("ACDEFGHIKLMNPQRSTVWY")}
PANEL = ["HLA-A11:01", "HLA-A24:02", "HLA-B40:01", "HLA-B58:01", "HLA-A33:03", "HLA-A02:01"]


def idx(p, j):
    return AA.get(p[j], 20)


def fit(train):
    lo = {}
    for a, g in train.groupby("mhc_clean"):
        pos, neg = np.ones((2, 21)), np.ones((2, 21))
        for p, l in zip(g.pep, g.label):
            if len(p) < 6:
                continue
            t = pos if l == 1 else neg
            t[0, idx(p, 1)] += 1
            t[1, idx(p, -1)] += 1
        lo[a] = np.log((pos / pos.sum(1, keepdims=True) + 1e-4) / (neg / neg.sum(1, keepdims=True) + 1e-4))
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.data_dir, "baselines_el.csv"))
    d["pep"] = d.pep.astype(str).str.strip().str.upper()
    d["mhc_clean"] = d.mhc.astype(str).str.replace("*", "", regex=False).str.strip()
    par = d.prot.astype(str).apply(lambda s: sum(map(ord, s)) % 2)
    train, test = d[par == 0], d[(par == 1) & (d.no_overlap == 1)].reset_index(drop=True)
    lo = fit(train)
    test["s"] = [0.0 if m not in lo else lo[m][0, idx(p, 1)] + lo[m][1, idx(p, -1)] for m, p in zip(test.mhc_clean, test.pep)]
    test["L"] = test.pep.str.len()
    test["key"] = list(zip(test.mhc_clean, test.L, test.pep.str[1], test.pep.str[-1]))
    for name, sel in [("Six-allele panel", test.mhc_clean.isin(PANEL)), ("All 24 alleles", pd.Series(True, index=test.index))]:
        t = test[sel]
        keys = set(t.loc[t.label == 1, "key"])
        n3 = t[(t.label == 1) | t.key.isin(keys)]
        print(f"{name}: Standard AUROC {roc_auc_score(t.label, t.s):.4f} | Anchor-matched AUROC {roc_auc_score(n3.label, n3.s):.4f} "
              f"(ligands {int(n3.label.sum())}, decoys {int((1 - n3.label).sum())})")


if __name__ == "__main__":
    main()
