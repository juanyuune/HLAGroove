#!/usr/bin/env python3
"""Score an external cohort (CSV with columns mhc, pep, label) with MixMHCpred 3.0 and/or NetMHCpan-4.2.

Examples
  python scripts/score_external_reference_tools.py --csv flu_a11_a_test.csv --max-len 14 --mixmhc-dir mixmhc --out flu_ref_scores.csv
  python scripts/score_external_reference_tools.py --csv stability_test.csv --min-len 8 --max-len 11 --nmhome netMHCpan-4.2 --platform-dir netMHCpan-4.2/Linux_x86_64 --out stab_ref_scores.csv
Rows with non-standard residues are kept in the output with empty scores and printed as a count. Scores kept: MixMHCpred 3.0 %Rank (lower is better) and NetMHCpan-4.2 Score_EL and %Rank_EL. See run_mixmhcpred3.py and run_netmhcpan42.py for licences.
"""
import argparse, os, re, subprocess, sys, tempfile
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--csv', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--min-len', type=int, default=8); ap.add_argument('--max-len', type=int, default=14)
ap.add_argument('--mixmhc-dir'); ap.add_argument('--nmhome'); ap.add_argument('--platform-dir')
ap.add_argument('--chunk', type=int, default=1000)
a = ap.parse_args()
d = pd.read_csv(a.csv); d['pep'] = d['pep'].astype(str).str.strip().str.upper()
d = d[d.pep.str.len().between(a.min_len, a.max_len)].reset_index(drop=True)
d['mhc_std'] = d['mhc'].str.replace('*', '', regex=False)          # HLA-A*01:01 -> HLA-A01:01
bad = ~d['pep'].str.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+')           # the tools reject unknown residues (X, B, Z, U ...)
print(f'{int(bad.sum())} of {len(d)} rows have a non-standard residue and are not scored (their score columns stay empty)')
out = d.copy()                                                      # all rows are kept in the output
d = d[~bad].reset_index(drop=True)
if a.mixmhc_dir:
    exe = os.path.join(os.path.abspath(a.mixmhc_dir), 'MixMHCpred'); parts = []
    for mhc, g in d.groupby('mhc_std'):
        al = re.sub(r'HLA-([ABC])(\d\d):(\d\d)', r'\1\2\3', mhc); peps = sorted(g.pep.unique())
        with tempfile.TemporaryDirectory() as t:
            i, o = os.path.join(t, 'i.txt'), os.path.join(t, 'o.txt'); open(i, 'w').write('\n'.join(peps) + '\n')
            r = subprocess.run([exe, '-i', i, '-o', o, '-a', al], capture_output=True, text=True)
            if r.returncode or not os.path.exists(o): sys.exit(f'MixMHCpred failed {al}: {r.stdout[-200:]}')
            s = pd.read_csv(o, sep='\t', comment='#')
        s = s.rename(columns={'Peptide': 'pep', f'%Rank_{al}': 'mixmhc3_rank'})[['pep', 'mixmhc3_rank']]
        parts.append(g[['mhc_std', 'pep']].drop_duplicates().merge(s, on='pep', how='left'))
    out = out.merge(pd.concat(parts), on=['mhc_std', 'pep'], how='left')
if a.nmhome:
    env = dict(os.environ, NMHOME=os.path.abspath(a.nmhome), NETMHCpan=os.path.abspath(a.platform_dir), TMPDIR=tempfile.gettempdir())
    exe = os.path.join(os.path.abspath(a.platform_dir), 'bin', 'netMHCpan-4.2'); rows = []
    for mhc, g in d.groupby('mhc_std'):
        peps = sorted(g.pep.unique())
        for ci in range(0, len(peps), a.chunk):
            with tempfile.TemporaryDirectory() as t:
                i = os.path.join(t, 'i.pep'); open(i, 'w').write('\n'.join(peps[ci:ci + a.chunk]) + '\n')
                r = subprocess.run([exe, '-p', i, '-a', mhc, '-l', ','.join(str(k) for k in range(a.min_len, a.max_len + 1))], capture_output=True, text=True, env=env)
            if r.returncode: sys.exit(f'NetMHCpan failed {mhc}: {r.stderr[-200:]}')
            for line in r.stdout.splitlines():
                f = line.split()
                if 'PEPLIST' in f:
                    k = f.index('PEPLIST'); rows.append((mhc, f[2], float(f[k + 1]), float(f[k + 2])))
        print(mhc, flush=True)
    s = pd.DataFrame(rows, columns=['mhc_std', 'pep', 'nmp42_score_el', 'nmp42_rank_el']).drop_duplicates(['mhc_std', 'pep'])
    out = out.merge(s, on=['mhc_std', 'pep'], how='left')
out.to_csv(a.out, index=False); print('wrote', a.out, len(out))
