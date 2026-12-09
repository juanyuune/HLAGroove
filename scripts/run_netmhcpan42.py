#!/usr/bin/env python3
"""Score every benchmark pair with NetMHCpan-4.2 (one run per allele, EL mode).

NetMHCpan-4.2 is licensed by DTU (free for academic use; download from the DTU Health Tech services page) and is NOT
included here. Point --nmhome at the unpacked netMHCpan-4.2 folder and --platform-dir at its binary folder
(Linux_x86_64 on a standard Linux machine). The version string of the copy used is printed and written to the output.

Parallel use: run with --shard 0/2 and --shard 1/2 in two shells, then once with --merge-only.
Usage: python scripts/run_netmhcpan42.py --data-dir DIR --nmhome PATH/netMHCpan-4.2 --platform-dir PATH/netMHCpan-4.2/Linux_x86_64 --out netmhcpan42_scores.csv
"""
import argparse, os, re, subprocess, sys, tempfile
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True); ap.add_argument('--nmhome', required=True)
ap.add_argument('--platform-dir', required=True); ap.add_argument('--out', default='netmhcpan42_scores.csv')
ap.add_argument('--shard', default='0/1', help='i/n: run only alleles with index % n == i (for parallel runs); the per-allele files are merged by --merge-only')
ap.add_argument('--subset', choices=['all', 'test', 'train'], default='all', help='test = parity odd and no_overlap = 1 (99,308 pairs); train = parity even; run test first')
ap.add_argument('--merge-only', action='store_true'); ap.add_argument('--cache-dir', default='nmp42_cache')
a = ap.parse_args()
d = pd.read_csv(os.path.join(a.data_dir, 'baselines_el.csv'), usecols=['mhc', 'pep', 'label', 'prot', 'no_overlap'])
par = d['prot'].apply(lambda s: sum(ord(c) for c in str(s)) % 2)
if a.subset == 'test': d = d[(par == 1) & (d['no_overlap'] == 1)]
elif a.subset == 'train': d = d[par == 0]
d = d[['mhc', 'pep', 'label']]
env = dict(os.environ, NMHOME=os.path.abspath(a.nmhome), NETMHCpan=os.path.abspath(a.platform_dir), TMPDIR=tempfile.gettempdir())
exe = os.path.join(os.path.abspath(a.platform_dir), 'bin', 'netMHCpan-4.2')
ver = open(os.path.join(os.path.abspath(a.nmhome), 'data', 'version')).read().strip()
print('version:', ver, flush=True)
os.makedirs(a.cache_dir, exist_ok=True)
si, sn = map(int, a.shard.split('/'))
parts = []
for idx, (mhc, g) in enumerate(d.groupby('mhc')):
    cf = os.path.join(a.cache_dir, mhc + '.csv')
    if a.merge_only:
        parts.append(pd.read_csv(cf)); continue
    if idx % sn != si: continue
    if os.path.exists(cf): print(mhc, 'cached', flush=True); continue
    peps = sorted(g.pep.unique())
    rows = []
    CH = 1000                                   # chunks of 1,000 peptides run several times faster per peptide than one large input
    for ci in range(0, len(peps), CH):
        raw = os.path.join(a.cache_dir, f'{mhc}.{ci // CH:04d}.raw')
        if not os.path.exists(raw):
            with tempfile.TemporaryDirectory() as t:
                inp = os.path.join(t, 'in.pep'); open(inp, 'w').write('\n'.join(peps[ci:ci + CH]) + '\n')
                r = subprocess.run([exe, '-p', inp, '-a', mhc, '-l', '8,9,10,11'], capture_output=True, text=True, env=env)
            if r.returncode: sys.exit(f'NetMHCpan failed for {mhc} chunk {ci // CH}: {r.stderr[-300:]}')
            open(raw, 'w').write(r.stdout)
        for line in open(raw):
            f = line.split()
            if 'PEPLIST' in f:                  # prediction lines only; the summary line has the token 'PEPLIST.'
                i = f.index('PEPLIST')
                rows.append((f[2], float(f[i + 1]), float(f[i + 2])))   # peptide, Score_EL, %Rank_EL
    s = pd.DataFrame(rows, columns=['pep', 'nmp42_score_el', 'nmp42_rank_el']).drop_duplicates('pep')
    m = g.merge(s, on='pep', how='left'); m['mhc'] = mhc
    print(mhc, len(peps), 'peptides', m.nmp42_score_el.isna().sum(), 'missing', flush=True)
    m.to_csv(cf, index=False)
if not a.merge_only: sys.exit(0)
out = pd.concat(parts); out['netmhcpan_version'] = ver
out.to_csv(a.out, index=False); print('wrote', a.out)
