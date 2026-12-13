#!/usr/bin/env python3
"""Score an external cohort (CSV with columns mhc, pep, label) with MixMHCpred 3.0 and/or NetMHCpan-4.2.
Examples
  python scripts/score_external_reference_tools.py --csv flu_a11_a_test.csv --max-len 14 --mixmhc-dir mixmhc --out flu_ref_scores.csv
  python scripts/score_external_reference_tools.py --csv stability_test.csv --min-len 8 --max-len 11 --nmhome netMHCpan-4.2 --platform-dir netMHCpan-4.2/Linux_x86_64 --out stab_ref_scores.csv
Rows with non-standard residues are kept with empty scores and counted in the printout. Scores kept: MixMHCpred 3.0 %Rank (lower is better) and NetMHCpan-4.2
Score_EL and %Rank_EL. See run_mixmhcpred3.py and run_netmhcpan42.py for the licences.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd

STANDARD_RESIDUES = "[ACDEFGHIKLMNPQRSTVWY]+"


def parse_args():
    parser = argparse.ArgumentParser(description="Score an external cohort with MixMHCpred 3.0 and/or NetMHCpan-4.2.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--max-len", type=int, default=14)
    parser.add_argument("--mixmhc-dir")
    parser.add_argument("--nmhome")
    parser.add_argument("--platform-dir")
    parser.add_argument("--chunk", type=int, default=1000)
    return parser.parse_args()


def load_cohort(args):
    """Cohort rows within the length range, and the subset of them with standard residues only."""
    cohort = pd.read_csv(args.csv)
    cohort["pep"] = cohort["pep"].astype(str).str.strip().str.upper()
    cohort = cohort[cohort.pep.str.len().between(args.min_len, args.max_len)].reset_index(drop=True)
    cohort["mhc_std"] = cohort["mhc"].str.replace("*", "", regex=False)          # HLA-A*01:01 -> HLA-A01:01
    nonstandard = ~cohort["pep"].str.fullmatch(STANDARD_RESIDUES)                # the tools reject unknown residues (X, B, Z, U ...)
    print(f"{int(nonstandard.sum())} of {len(cohort)} rows have a non-standard residue and are not scored (their score columns stay empty)")
    return cohort, cohort[~nonstandard].reset_index(drop=True)


def score_mixmhcpred(scorable, mixmhc_dir):
    """MixMHCpred 3.0 %Rank for each (mhc_std, pep), one run per allele."""
    exe = os.path.join(os.path.abspath(mixmhc_dir), "MixMHCpred")
    parts = []
    for mhc, group in scorable.groupby("mhc_std"):
        allele = re.sub(r"HLA-([ABC])(\d\d):(\d\d)", r"\1\2\3", mhc)
        peptides = sorted(group.pep.unique())
        with tempfile.TemporaryDirectory() as tmp:
            infile, outfile = os.path.join(tmp, "i.txt"), os.path.join(tmp, "o.txt")
            with open(infile, "w") as handle:
                handle.write("\n".join(peptides) + "\n")
            result = subprocess.run([exe, "-i", infile, "-o", outfile, "-a", allele], capture_output=True, text=True)
            if result.returncode or not os.path.exists(outfile):
                sys.exit(f"MixMHCpred failed {allele}: {result.stdout[-200:]}")
            table = pd.read_csv(outfile, sep="\t", comment="#")
        table = table.rename(columns={"Peptide": "pep", f"%Rank_{allele}": "mixmhc3_rank"})[["pep", "mixmhc3_rank"]]
        parts.append(group[["mhc_std", "pep"]].drop_duplicates().merge(table, on="pep", how="left"))
    return pd.concat(parts)


def score_netmhcpan(scorable, args):
    """NetMHCpan-4.2 Score_EL and %Rank_EL for each (mhc_std, pep), one run per allele in chunks."""
    env = dict(os.environ, NMHOME=os.path.abspath(args.nmhome), NETMHCpan=os.path.abspath(args.platform_dir), TMPDIR=tempfile.gettempdir())
    exe = os.path.join(os.path.abspath(args.platform_dir), "bin", "netMHCpan-4.2")
    lengths = ",".join(str(k) for k in range(args.min_len, args.max_len + 1))
    rows = []
    for mhc, group in scorable.groupby("mhc_std"):
        peptides = sorted(group.pep.unique())
        for start in range(0, len(peptides), args.chunk):
            with tempfile.TemporaryDirectory() as tmp:
                infile = os.path.join(tmp, "i.pep")
                with open(infile, "w") as handle:
                    handle.write("\n".join(peptides[start:start + args.chunk]) + "\n")
                result = subprocess.run([exe, "-p", infile, "-a", mhc, "-l", lengths], capture_output=True, text=True, env=env)
            if result.returncode:
                sys.exit(f"NetMHCpan failed {mhc}: {result.stderr[-200:]}")
            for line in result.stdout.splitlines():
                fields = line.split()
                if "PEPLIST" in fields:
                    k = fields.index("PEPLIST")
                    rows.append((mhc, fields[2], float(fields[k + 1]), float(fields[k + 2])))
        print(mhc, flush=True)
    scores = pd.DataFrame(rows, columns=["mhc_std", "pep", "nmp42_score_el", "nmp42_rank_el"])
    return scores.drop_duplicates(["mhc_std", "pep"])


def main():
    args = parse_args()
    cohort, scorable = load_cohort(args)
    out = cohort.copy()                                                          # all rows are kept in the output
    if args.mixmhc_dir:
        out = out.merge(score_mixmhcpred(scorable, args.mixmhc_dir), on=["mhc_std", "pep"], how="left")
    if args.nmhome:
        out = out.merge(score_netmhcpan(scorable, args), on=["mhc_std", "pep"], how="left")
    out.to_csv(args.out, index=False)
    print("wrote", args.out, len(out))


if __name__ == "__main__":
    main()
