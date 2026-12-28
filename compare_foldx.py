#!/usr/bin/env python

"""
    Question 6 of the report: how does our direct analysis compare with FoldX?

    Compares ddG(Ala) of our energy function (alanine_scanning.py) with the ddG_bind of FoldX
    (run_foldx.py) residue by residue: scatter plot, Spearman / Pearson correlation and the
    overlap of the hot spots of the two methods.

    CALL python3 compare_foldx.py --ours results_7A/alanine_scanning/alanine_scanning_AB_7A.csv \
         --foldx foldx_AB/foldx_results.csv --out results_7A/foldx_AB
    For other tables (e.g. the variants of Step 5) use --ours_col, --ours_label and --subset.
"""
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

parser = argparse.ArgumentParser(prog='compare_foldx', description='Our energies vs FoldX')
parser.add_argument('--ours', required=True, help='our table (csv)')
parser.add_argument('--ours_label', default='label', help='column of the residue / variant name')
parser.add_argument('--ours_col', default='ddg', help='column with our ddG')
parser.add_argument('--foldx', required=True, help='foldx_results.csv of run_foldx.py')
parser.add_argument('--subset', default='Ala', help="rows of the FoldX table to use: 'Ala' or 'variant'")
parser.add_argument('--hotspot', type=float, default=2.0, help='ddG (kcal/mol) of a hot spot')
parser.add_argument('--out', required=True, help='prefix of the output files')
args = parser.parse_args()

with open(args.ours) as fh:
    ours = {r[args.ours_label]: float(r[args.ours_col]) for r in csv.DictReader(fh)}
with open(args.foldx) as fh:
    fx = {r['label']: float(r['ddG_bind_foldx']) for r in csv.DictReader(fh) if r['type'] == args.subset}
labels = [l for l in fx if l in ours]
x = np.array([ours[l] for l in labels])
y = np.array([fx[l] for l in labels])
if len(labels) < 3:
    raise SystemExit(f'Only {len(labels)} common labels between the tables')

rho, p_rho = spearmanr(x, y)
r, p_r = pearsonr(x, y)
h_x, h_y = x >= args.hotspot, y >= args.hotspot
common = int((h_x & h_y).sum())
txt = (f'common residues / variants {len(labels)}\n'
       f'Spearman rho {rho:.3f} (p = {p_rho:.1e})\nPearson r {r:.3f} (p = {p_r:.1e})\n'
       f'hot spots (ddG >= {args.hotspot}): ours {int(h_x.sum())}, FoldX {int(h_y.sum())}, both {common}\n'
       f'same sign: {int(((x > 0) == (y > 0)).sum())} / {len(labels)}\n')
print(txt)
with open(args.out + '_summary.txt', 'w') as fh:
    fh.write(txt)
with open(args.out + '_table.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['label', 'ddG_ours', 'ddG_foldx'])
    for l, a, b in zip(labels, x, y):
        w.writerow([l, f'{a:.3f}', f'{b:.3f}'])

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(x, y, s=20, c='tab:blue')
lim = [min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1]
ax.plot(lim, lim, c='grey', lw=0.8, ls='--')
ax.axhline(0, c='k', lw=0.5)
ax.axvline(0, c='k', lw=0.5)
for i in np.argsort(-np.abs(x - y))[:8]:           # label the residues where the methods differ most
    ax.annotate(labels[i], (x[i], y[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
ax.set_xlabel(r'$\Delta\Delta G$ our energy function (kcal/mol)')
ax.set_ylabel(r'$\Delta\Delta G_{bind}$ FoldX (kcal/mol)')
ax.set_title(f'Our analysis vs FoldX (Spearman rho = {rho:.2f})')
fig.tight_layout()
fig.savefig(args.out + '.png', dpi=200)
