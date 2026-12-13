#!/usr/bin/env python3
"""Summarise the kernel scan: AUROC of the Standard and Anchor-matched tiers (six-allele panel and all 24 alleles) per configuration.
Usage: python scripts/summarize_scan.py [scan]      (scan = folder of the <name>_seed42.log files of run_kernel_scan.sh; default scan)
Only logs with all six tier lines (two panels, three tiers) are listed, so unfinished runs are left out.
"""
import glob
import os
import re
import sys

TIER_LINE = re.compile(r"(Six-allele panel|All 24 alleles) \| (\S+) .*'AUROC': ([\d.]+)")   # a line printed by print_tiers
LOG_SUFFIX = "_seed42.log"


def read_log(path):
    """{(panel, tier): AUROC}, with the panel shortened to 'Six' or 'All'."""
    aurocs = {}
    with open(path) as log:
        for line in log:
            match = TIER_LINE.match(line)
            if match:
                aurocs[(match.group(1)[:3], match.group(2))] = float(match.group(3))
    return aurocs


def main():
    scan_dir = sys.argv[1] if len(sys.argv) > 1 else "scan"
    rows = []
    for path in sorted(glob.glob(os.path.join(scan_dir, "*" + LOG_SUFFIX))):
        aurocs = read_log(path)
        if len(aurocs) == 6:
            rows.append((os.path.basename(path)[:-len(LOG_SUFFIX)], aurocs))
    print("config,panel_standard,panel_anchor,all24_standard,all24_anchor")
    for name, a in rows:
        print(f"{name},{a[('Six', 'Standard')]:.4f},{a[('Six', 'Anchor-matched')]:.4f},{a[('All', 'Standard')]:.4f},{a[('All', 'Anchor-matched')]:.4f}")


if __name__ == "__main__":
    main()
