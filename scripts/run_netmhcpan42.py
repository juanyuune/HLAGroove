#!/usr/bin/env python3
"""Score every benchmark pair with NetMHCpan-4.2 (one run per allele, EL mode).
NetMHCpan-4.2 is licensed by DTU (free for academic use; DTU Health Tech services page) and is NOT included here. Point --nmhome at the unpacked
netMHCpan-4.2 folder and --platform-dir at its binary folder (Linux_x86_64 on a standard Linux machine). The version string of the copy used is written to the output.
Parallel use: run with --shard 0/2 and --shard 1/2 in two shells, then once with --merge-only.
Usage: python scripts/run_netmhcpan42.py --data-dir DIR --nmhome PATH/netMHCpan-4.2 --platform-dir PATH/netMHCpan-4.2/Linux_x86_64 --out netmhcpan42_scores.csv
"""
import argparse
import os
import subprocess
import sys
import tempfile

import pandas as pd

CHUNK = 1000    # chunks of 1,000 peptides run several times faster per peptide than one large input
LENGTHS = "8,9,10,11"


def parse_args():
    parser = argparse.ArgumentParser(description="Score the benchmark pairs with NetMHCpan-4.2 (EL mode).")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--nmhome", required=True)
    parser.add_argument("--platform-dir", required=True)
    parser.add_argument("--out", default="netmhcpan42_scores.csv")
    parser.add_argument("--shard", default="0/1",
                        help="i/n: run only alleles with index %% n == i (for parallel runs); the per-allele files are merged by --merge-only")
    parser.add_argument("--subset", choices=["all", "test", "train"], default="all",
                        help="test = parity odd and no_overlap = 1 (99,308 pairs); train = parity even; run test first")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--cache-dir", default="nmp42_cache")
    return parser.parse_args()


def load_pairs(args):
    """Benchmark pairs (mhc, pep, label) of the chosen subset."""
    data = pd.read_csv(os.path.join(args.data_dir, "baselines_el.csv"), usecols=["mhc", "pep", "label", "prot", "no_overlap"])
    parity = data["prot"].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
    if args.subset == "test":
        data = data[(parity == 1) & (data["no_overlap"] == 1)]
    elif args.subset == "train":
        data = data[parity == 0]
    return data[["mhc", "pep", "label"]]


def read_predictions(raw_file):
    """(peptide, Score_EL, %Rank_EL) of every prediction line of one raw NetMHCpan output."""
    rows = []
    for line in open(raw_file):
        fields = line.split()
        if "PEPLIST" in fields:                  # prediction lines only; the summary line has the token 'PEPLIST.'
            i = fields.index("PEPLIST")
            rows.append((fields[2], float(fields[i + 1]), float(fields[i + 2])))
    return rows


def score_allele(mhc, group, exe, env, cache_dir):
    """Run NetMHCpan for one allele in chunks (raw outputs are kept in the cache) and merge the scores onto its pairs."""
    peptides = sorted(group.pep.unique())
    rows = []
    for start in range(0, len(peptides), CHUNK):
        raw = os.path.join(cache_dir, f"{mhc}.{start // CHUNK:04d}.raw")
        if not os.path.exists(raw):
            with tempfile.TemporaryDirectory() as tmp:
                infile = os.path.join(tmp, "in.pep")
                with open(infile, "w") as handle:
                    handle.write("\n".join(peptides[start:start + CHUNK]) + "\n")
                result = subprocess.run([exe, "-p", infile, "-a", mhc, "-l", LENGTHS], capture_output=True, text=True, env=env)
            if result.returncode:
                sys.exit(f"NetMHCpan failed for {mhc} chunk {start // CHUNK}: {result.stderr[-300:]}")
            with open(raw, "w") as handle:
                handle.write(result.stdout)
        rows.extend(read_predictions(raw))
    scores = pd.DataFrame(rows, columns=["pep", "nmp42_score_el", "nmp42_rank_el"]).drop_duplicates("pep")
    merged = group.merge(scores, on="pep", how="left")
    merged["mhc"] = mhc
    print(mhc, len(peptides), "peptides", merged.nmp42_score_el.isna().sum(), "missing", flush=True)
    return merged


def main():
    args = parse_args()
    pairs = load_pairs(args)
    nmhome = os.path.abspath(args.nmhome)
    platform_dir = os.path.abspath(args.platform_dir)
    env = dict(os.environ, NMHOME=nmhome, NETMHCpan=platform_dir, TMPDIR=tempfile.gettempdir())
    exe = os.path.join(platform_dir, "bin", "netMHCpan-4.2")
    version = open(os.path.join(nmhome, "data", "version")).read().strip()
    print("version:", version, flush=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    shard_index, shard_count = map(int, args.shard.split("/"))

    parts = []
    for idx, (mhc, group) in enumerate(pairs.groupby("mhc")):
        cache_file = os.path.join(args.cache_dir, mhc + ".csv")
        if args.merge_only:
            parts.append(pd.read_csv(cache_file))
            continue
        if idx % shard_count != shard_index:
            continue
        if os.path.exists(cache_file):
            print(mhc, "cached", flush=True)
            continue
        score_allele(mhc, group, exe, env, args.cache_dir).to_csv(cache_file, index=False)
    if not args.merge_only:
        return

    merged = pd.concat(parts)
    merged["netmhcpan_version"] = version
    merged.to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
