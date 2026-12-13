#!/usr/bin/env python3
"""Overlap of the stability-assay set and the first influenza A scan (Tables 7 and 8) with the training pool.
Training pool = rows of baselines_el.csv whose source-protein parity (sum of character codes mod 2) is 0, as in the reproduction scripts.
Reports the peptide-allele pairs, peptides and source proteins shared with the training pool; reads files only, trains and scores nothing.
Usage: python scripts/check_external_overlap.py --data-dir DIR   (DIR holds baselines_el.csv, stability_test.csv, baselines_flu_a11_a.csv)
"""
import argparse

import pandas as pd

LENGTH_RANGE = (8, 11)      # stability peptides kept, as in code/verify_stability.py
STABLE_ABOVE = 0.5          # a stability complex is stable when its label exceeds this


def parse_args():
    parser = argparse.ArgumentParser(description="Overlap of the external sets with the training pool.")
    parser.add_argument("--data-dir", required=True)
    return parser.parse_args()


def training_pool(data_dir):
    base = pd.read_csv(data_dir + "/baselines_el.csv")
    parity = base["prot"].astype(str).apply(lambda s: sum(ord(c) for c in s) % 2)
    return base[parity == 0]


def report(name, cohort, positive, pairs, peptides, proteins):
    in_pool = [pair in pairs for pair in zip(cohort.mhc, cohort.pep)]
    positives_in_pool = int((pd.Series(in_pool, index=cohort.index) & positive).sum())
    print(f"{name}: {len(cohort)} rows, {int(positive.sum())} positives | "
          f"pairs in training: {sum(in_pool)} (positives among them: {positives_in_pool}) "
          f"| peptides in training (any allele): {int(cohort.pep.isin(peptides).sum())} "
          f"| rows with a source protein in training: {int(cohort.prot.astype(str).isin(proteins).sum())}")


def main():
    data_dir = parse_args().data_dir
    train = training_pool(data_dir)
    pairs = set(zip(train.mhc, train.pep))
    peptides = set(train.pep)
    proteins = set(train.prot.astype(str))
    print(f"training pool: {len(train)} rows, {int((train.label == 1).sum())} ligands")

    stability = pd.read_csv(data_dir + "/stability_test.csv")
    stability = stability[(stability.pep.str.len() >= LENGTH_RANGE[0]) & (stability.pep.str.len() <= LENGTH_RANGE[1])]
    influenza = pd.read_csv(data_dir + "/baselines_flu_a11_a.csv")
    report("stability (8-11-mers)", stability, stability.label > STABLE_ABOVE, pairs, peptides, proteins)
    report("influenza A scan a", influenza, influenza.label == 1, pairs, peptides, proteins)


if __name__ == "__main__":
    main()
