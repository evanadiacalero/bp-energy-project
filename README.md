# bp-energy-project
A repository comprising all necessary scripts done for the energy analysis project of the Biophysics subject at UPC, Bachelor's in Bioinformatics, 2026/2027.

## Pipeline (interface cut-off 7 A)
All commands need `forcefield.py`, the NACCESS binary (`--naccess`) and the files of Step 1
(`2vgb_amberff.pdbqt`, `2vgb_amberff.vdwprm`).

1. `analysis.py` - interaction energy between two chains, residue decomposition, cut-off scan,
   interface from distances and from energies (+ overlap), table of main interactions and their type:
   `python3 analysis.py --naccess NACCESS/naccess --vdw 2vgb_amberff.vdwprm --cutoff 7 --clash_hh 1.8 --clash_heavy 2.5 --chains A B --outdir results_7A/interface_AB --tag _AB_7A 2vgb_amberff.pdbqt`
2. `alanine_scanning.py` - Ala scan of the interface residues (run it on the PDBQT of the two chains only, e.g. the `*_AB.pdbqt` written by analysis.py):
   `python3 alanine_scanning.py --naccess NACCESS/naccess --vdw 2vgb_amberff.vdwprm --cutoff 7 --chains A B --clash_hh 1.8 --clash_heavy 2.5 --out results_7A/alanine_scanning/alanine_scanning_AB_7A.png 2vgb_amberff_AB.pdbqt`
3. `compare_ala_vs_direct.py` - Ala scan vs direct residue energies (question 4).
4. `Pymol visualisation copy/interface_images.pml` - images of the interface (Step 4).
5. `run_step5_gromacs.py`, `plot_step5_ddg.py` - PKLR variants (Step 5).
6. `run_foldx.py`, `compare_foldx.py` - same analysis with FoldX and comparison (needs a FoldX licence).

Results: see `results_7A/SUMMARY.md`.
