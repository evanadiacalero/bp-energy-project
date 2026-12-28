# Results at a 7 A interface cut-off (all four contacts of the 2VGB tetramer)

dG = E_elec + E_vdw + dG_solv (kcal/mol). "Raw" = as computed from the PDBQT; "filtered" = the direct
(elec + VdW) energy of residue pairs that clash in the model is left out
(`--clash_hh 1.8 --clash_heavy 2.5`: H...H < 1.8 A or heavy atoms < 2.5 A; H...O/N hydrogen bonds are kept).

| Interface | Residues at 7 A | dG raw | dG filtered | Pairs excluded | Jaccard (distance vs energy interface) | Spearman Ala-scan vs direct energy |
|---|---|---|---|---|---|---|
| A-B | 66 + 65 | -53.4 | -104.9 | ARG442A-ARG442B | 0.64 | -0.79 |
| C-D | 67 + 66 | -83.2 | -107.6 | ARG435C-ARG443D, ARG442C-ARG442D, ILE567C-ARG569D | 0.61 | -0.85 |
| A-C | 132 + 130 | -266.5 | -367.3 | LEU223A-LYS380C, GLU347A-ALA423C, ALA423A-GLU347C | 0.56 | -0.89 |
| B-D | 124 + 126 | -324.4 | -403.1 | GLU347B-ALA423D, ALA423B-GLU347D | 0.58 | -0.85 |
| A-D | 4 + 4 | +0.2 | +0.2 | none | n/a (no real interface) | not run |

* A-B and C-D are the same (symmetry related) dimer interface, A-C and B-D the second, larger one; A-D hardly touch.
* The only heavy-atom clash is ARG442A-ARG442B (NH2...NH2 2.38 A, already in the deposited 2VGB model, 2.73 A resolution);
  pdb2gmx then puts the two HH21 hydrogens 0.72 A apart (+51.5 kcal/mol). All other excluded pairs are H...H contacts < 1.8 A.
* Folders: `interface_XY/` (analysis.py outputs), `alanine_scanning/` (alanine_scanning.py + compare_ala_vs_direct.py),
  `unfiltered_AB/` (A-B without any exclusion), `../logs/` (console output of every run).
* Old 5 A results (analysis on the full tetramer file for the Ala scan) are in `../old_results_5A/`.
