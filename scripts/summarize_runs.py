#!/usr/bin/env python3
"""Mean and standard deviation over seeds of the AUROC on the Standard, Anchor-matched and Rare-anchor tiers (six-allele panel and all 24 alleles)
for every variant log in runs/ (written by run_ablations.sh). Compare with Table 4 (single run) and Table S3 (five seeds, original analysis).
Usage: python scripts/summarize_runs.py runs
"""
import collections
import glob
import re
import statistics
import sys

TIER_LINE = re.compile(r"(Six-allele panel|All 24 alleles) \| (\S+) .*'AUROC': ([\d.]+)")   # a line printed by print_tiers


def read_logs(runs_dir):
    """variant name -> {(panel, tier): AUROC of each seed}, in file order (variant_seed<N>.log)."""
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(runs_dir + "/*_seed*.log")):
        name = re.sub(r"_seed\d+\.log$", "", path.split("/")[-1])
        with open(path) as log:
            for line in log:
                match = TIER_LINE.match(line)
                if match:
                    runs[name][(match.group(1), match.group(2))].append(float(match.group(3)))
    return runs


def main():
    for name, tiers in read_logs(sys.argv[1]).items():
        print(name)
        for (panel, tier), aurocs in tiers.items():
            sd = statistics.stdev(aurocs) if len(aurocs) > 1 else float("nan")
            print(f"  {panel:17s} {tier:15s} n={len(aurocs)} AUROC {statistics.mean(aurocs):.4f} +/- {sd:.4f}")


if __name__ == "__main__":
    main()
