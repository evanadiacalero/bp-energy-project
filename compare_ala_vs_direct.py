#!/usr/bin/env python

"""
    Question 4 of the report: does Ala scanning give the same information as the
    direct interaction energies of the residues?

    Reads
      - the table of Ala scanning (alanine_scanning.py):  label, chain, resnum, ddg, ...
      - the energy of every residue (analysis.py):         residue (e.g. ARG442A), E_residue
    and compares, for the residues of the Ala scan,
      ddG(Ala) (positive = the wild type residue stabilises the complex)
      with the direct energy of the residue e_res (negative = favourable)
    The two have opposite sign convention: if both measure the same, they are
    negatively correlated (Spearman rho < 0).

    CALL python3 compare_ala_vs_direct.py --ala alanine_scanning_AB_7A.csv \
         --res 2vgb_amberff_AB_7A_residue_energies.csv --out compare_AB_7A
"""
import argparse
import csv
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr


parser = argparse.ArgumentParser(prog='compare_ala_vs_direct',
                                 description='Compare Ala scanning with the direct residue energies')
parser.add_argument('--ala', required=True, help='csv from alanine_scanning.py')
parser.add_argument('--res', required=True, help='*_residue_energies.csv from analysis.py')
parser.add_argument('--out', required=True, help='prefix of the output files')
parser.add_argument('--hotspot', type=float, default=2.0,
                    help='ddG (kcal/mol) from which a residue is a hot spot (default 2.0)')
parser.add_argument('--label_n', type=int, default=8, help='number of residues labelled in the plot')
args = parser.parse_args()

# ---- direct energy of every residue: key (chain, residue number) -----------------
direct = {}
with open(args.res) as fh:
    for row in csv.DictReader(fh):
        m = re.match(r'([A-Z]{3})(-?\d+)([A-Za-z])$', row['residue'])     # ARG442A
        direct[(m.group(3), int(m.group(2)))] = float(row['E_residue'])

# ---- Ala scanning ------------------------------------------------------------------
rows = []
with open(args.ala) as fh:
    for row in csv.DictReader(fh):
        key = (row['chain'], int(row['resnum']))
        if key in direct:
            rows.append((row['label'], float(row['ddg']), direct[key]))
labels = [r[0] for r in rows]
ddg = np.array([r[1] for r in rows])
e_res = np.array([r[2] for r in rows])

rho, p_rho = spearmanr(ddg, e_res)
r, p_r = pearsonr(ddg, e_res)
hot = ddg >= args.hotspot                                  # hot spots from the Ala scan
n_hot = int(hot.sum())
top_direct = np.zeros(len(e_res), dtype=bool)              # the n_hot most favourable residues
top_direct[np.argsort(e_res)[:n_hot]] = True
common = int((hot & top_direct).sum())
same_sign = int(((ddg > 0) == (e_res < 0)).sum())          # both say stabilising / destabilising

with open(args.out + '_summary.txt', 'w') as fh:
    txt = (f'residues compared {len(rows)}\n'
           f'Spearman rho (ddG_Ala vs e_res) {rho:.3f} (p = {p_rho:.1e})\n'
           f'Pearson r {r:.3f} (p = {p_r:.1e})\n'
           f'hot spots (ddG >= {args.hotspot}): {n_hot}\n'
           f'  of them among the {n_hot} residues with the most favourable direct energy: {common}\n'
           f'residues with the same sign in both methods: {same_sign} / {len(rows)}\n')
    fh.write(txt)
print(txt)

with open(args.out + '_table.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['label', 'ddG_Ala', 'E_residue_direct', 'hot_spot', 'top_direct'])
    for l, d, e, h, t in zip(labels, ddg, e_res, hot, top_direct):
        w.writerow([l, f'{d:.3f}', f'{e:.3f}', bool(h), bool(t)])

# ---- plot ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(e_res[~hot], ddg[~hot], s=18, c='tab:grey', label=f'ddG < {args.hotspot}')
ax.scatter(e_res[hot], ddg[hot], s=22, c='tab:red', label=f'hot spot (ddG >= {args.hotspot})')
ax.axhline(0, c='k', lw=0.5)
ax.axvline(0, c='k', lw=0.5)
# label the residues that differ most from the trend and the largest ones
z = (ddg - ddg.mean()) / (ddg.std() or 1.) + (e_res - e_res.mean()) / (e_res.std() or 1.)
for i in np.argsort(-np.abs(ddg) - np.abs(e_res))[:args.label_n]:
    ax.annotate(labels[i], (e_res[i], ddg[i]), fontsize=7, xytext=(3, 3), textcoords='offset points')
ax.set_xlabel('Direct energy of the residue, $e_{res}$ (kcal/mol)')
ax.set_ylabel(r'$\Delta\Delta G_{Ala}$ (kcal/mol)')
ax.set_title(f'Ala scanning vs direct energy (Spearman rho = {rho:.2f})')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(args.out + '.png', dpi=200)
