"""Summarise the kernel scan: AUROC of the Standard and Anchor-matched tiers (six-allele panel and all 24 alleles) per configuration."""
import re, sys, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else 'scan'
rows = []
for f in sorted(glob.glob(os.path.join(d, '*_seed42.log'))):
    r = {}
    for line in open(f):
        m = re.match(r"(Six-allele panel|All 24 alleles) \| (\S+) .*'AUROC': ([\d.]+)", line)
        if m: r[(m.group(1)[:3], m.group(2))] = float(m.group(3))
    if len(r) == 6: rows.append((os.path.basename(f)[:-11], r))
print('config,panel_standard,panel_anchor,all24_standard,all24_anchor')
for n, r in rows:
    print(f"{n},{r[('Six','Standard')]:.4f},{r[('Six','Anchor-matched')]:.4f},{r[('All','Standard')]:.4f},{r[('All','Anchor-matched')]:.4f}")
