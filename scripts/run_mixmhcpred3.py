#!/usr/bin/env python3
"""Score every benchmark pair with MixMHCpred 3.0 (one run per allele).
Usage:
  git clone https://github.com/GfellerLab/MixMHCpred mixmhc   # note the commit: git -C mixmhc rev-parse HEAD
  python scripts/run_mixmhcpred3.py --data-dir DIR --mixmhc-dir mixmhc --out mixmhcpred3_scores.csv
DIR holds baselines_el.csv (columns mhc, pep, label). MixMHCpred 3.0 is free for academic use; a for-profit user needs a separate
licence from the Ludwig Institute for Cancer Research (see its README). The output has one row per (mhc, pep): allele-specific score and %Rank.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Score the benchmark pairs with MixMHCpred 3.0.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--mixmhc-dir", required=True, help="Clone of the MixMHCpred repository.")
    parser.add_argument("--out", default="mixmhcpred3_scores.csv")
    return parser.parse_args()


def mixmhc_allele_name(mhc):
    """HLA-A02:01 -> A0201, the spelling MixMHCpred expects."""
    return re.sub(r"HLA-([ABC])(\d\d):(\d\d)", r"\1\2\3", mhc)


def run_mixmhcpred(exe, allele, peptides):
    """Run MixMHCpred for one allele and return its table (columns pep, mixmhc3_score, mixmhc3_rank)."""
    with tempfile.TemporaryDirectory() as tmp:
        infile, outfile = os.path.join(tmp, "in.txt"), os.path.join(tmp, "out.txt")
        with open(infile, "w") as handle:
            handle.write("\n".join(peptides) + "\n")
        result = subprocess.run([exe, "-i", infile, "-o", outfile, "-a", allele], capture_output=True, text=True)
        if result.returncode or not os.path.exists(outfile):
            sys.exit(f"MixMHCpred failed for {allele}: {result.stdout[-300:]} {result.stderr[-300:]}")
        table = pd.read_csv(outfile, sep="\t", comment="#")
    table = table.rename(columns={"Peptide": "pep", f"Score_{allele}": "mixmhc3_score", f"%Rank_{allele}": "mixmhc3_rank"})
    return table[["pep", "mixmhc3_score", "mixmhc3_rank"]]


def main():
    args = parse_args()
    benchmark = pd.read_csv(os.path.join(args.data_dir, "baselines_el.csv"), usecols=["mhc", "pep", "label"])
    exe = os.path.join(os.path.abspath(args.mixmhc_dir), "MixMHCpred")
    parts = []
    for mhc, group in benchmark.groupby("mhc"):
        allele = mixmhc_allele_name(mhc)
        peptides = sorted(group.pep.unique())
        scores = run_mixmhcpred(exe, allele, peptides)
        merged = group.merge(scores, on="pep", how="left")
        merged["mhc"] = mhc
        print(mhc, allele, len(peptides), "peptides", merged.mixmhc3_score.isna().sum(), "missing", flush=True)
        parts.append(merged)
    pd.concat(parts).to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
