#!/usr/bin/env python3
"""Three-tier evaluation of a reference predictor's scores, with the protocol of the manuscript.
Threshold: MCC-maximising cut-off on the training pool (source-protein parity even); test pairs: parity odd and no_overlap = 1.
Usage: python scripts/evaluate_reference_scores.py --data-dir DIR [--scores mixmhcpred3_scores.csv --column mixmhc3_score] [--out FILE]
Without --scores, the columns netmhc, mixmhc and flurry of baselines_el.csv are evaluated.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

CODE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")
sys.path.insert(0, CODE_DIR)
import reproduce_hlagroove_mcnn_v5_2 as rep  # noqa: E402

DEFAULT_COLUMNS = ["netmhc", "mixmhc", "flurry"]


def parse_args():
    parser = argparse.ArgumentParser(description="Three-tier evaluation of a reference predictor's scores.")
    parser.add_argument("--data-dir", required=True, help="Directory with baselines_el.csv.")
    parser.add_argument("--scores", help="CSV with columns mhc, pep and the score column.")
    parser.add_argument("--column", help="Score column of --scores.")
    parser.add_argument("--out", help="Write the results table to this CSV.")
    return parser.parse_args()


def load_benchmark(args):
    """Benchmark table, the score columns to evaluate, and the training pool and test set."""
    df = pd.read_csv(os.path.join(args.data_dir, "baselines_el.csv"))
    if args.scores:
        scores = pd.read_csv(args.scores)[["mhc", "pep", args.column]].drop_duplicates(["mhc", "pep"])
        df = df.merge(scores, on=["mhc", "pep"], how="left")
        columns = [args.column]
    else:
        columns = DEFAULT_COLUMNS
    parity = df["prot"].apply(lambda x: sum(ord(c) for c in str(x)) % 2)
    train = df[parity == 0].reset_index(drop=True)
    test = df[(parity == 1) & (df["no_overlap"] == 1)].reset_index(drop=True)
    return columns, train, test


def evaluate_column(column, train, test):
    """One row per panel and tier for one score column; missing scores take the lowest training score."""
    floor = train[column].min()
    threshold = rep.opt_mcc_threshold(train["label"].values.astype(int), train[column].fillna(floor).values.astype(float))
    scores = test[column].fillna(floor).values.astype(float)
    y = test["label"].values.astype(int)
    panels = (("Six-allele panel", test["mhc"].isin(rep.PANEL_ALLELES).values), ("All 24 alleles", np.ones(len(test), bool)))
    rows = []
    for panel, mask in panels:
        sub = test[mask].reset_index(drop=True)
        for tier, sel in rep.tier_subsets(sub).items():
            metrics = rep.six_metrics(y[mask][sel], scores[mask][sel], threshold)
            row = dict(Panel=panel, Tier=tier, Model=column, N_Pos=int(y[mask][sel].sum()),
                       N_Neg=int((1 - y[mask][sel]).sum()), **metrics)
            rows.append(row)
            print(panel, tier, column, row["N_Pos"], row["N_Neg"], metrics, flush=True)
    return rows


def main():
    args = parse_args()
    columns, train, test = load_benchmark(args)
    rows = []
    for column in columns:
        rows.extend(evaluate_column(column, train, test))
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
