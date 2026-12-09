"""Mean and standard deviation over seeds of the AUROC on the Standard, Anchor-matched and Rare-anchor tiers
(six-allele panel and all 24 alleles) for every variant log in runs/ (written by run_ablations.sh).
Compare with Table 4 (single run) and Table S4 (five seeds, original analysis)."""
import re, sys, glob, collections, statistics as st
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(sys.argv[1] + "/*_seed*.log")):
    name = re.sub(r"_seed\d+\.log$", "", f.split("/")[-1])
    for line in open(f):
        m = re.match(r"(Six-allele panel|All 24 alleles) \| (\S+) .*'AUROC': ([\d.]+)", line)
        if m:
            runs[name][(m.group(1), m.group(2))].append(float(m.group(3)))
for name, d in runs.items():
    print(name)
    for (panel, tier), v in d.items():
        sd = st.stdev(v) if len(v) > 1 else float("nan")
        print(f"  {panel:17s} {tier:15s} n={len(v)} AUROC {st.mean(v):.4f} +/- {sd:.4f}")
