#!/usr/bin/env python3
"""
Automates Step 5 using biobb_structure_checking + GROMACS + prepare_files_from_gromacs.py + analysis.py
"""

import csv
import os
import subprocess
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, "..", "NACCESS"))
sys.path.insert(0, _here)

# Prevent analysis.py top-level parser from running on import if it lacks if __name__ == '__main__'
from forcefield import VdwParamset

# ==============================================================================
# 1. CONFIGURATION — Update these to match your Step 1 GROMACS setup
# ==============================================================================
WT_PDB = "2vgb_fixed.pdb"               # Clean wild-type PDB (input for check_structure)
WT_PDBQT = "2vgb_amberff.pdbqt"                 # Wild-type PDBQT generated in Step 1
WT_VDWPRM = "2vgb_amberff.vdwprm"               # Wild-type vdwprm generated in Step 1
NACCESS_BIN = "/home/eva/bp_2026/BioPhysics/BioPhysics-master/Energy_analysis_project/NACCESS/naccess"
MDP_FILE = "empty.mdp"                  # Any valid .mdp file from Step 1 (for grompp -pp)
GROMACS_FF = "amber99sb-ildn"           # Same AMBER forcefield used in Step 1
CHAINS = ("A", "B")
OUT_DIR = "step5_mutants"
SUMMARY_CSV = "step5_variants_ddg.csv"

# Selected disease-causing interface variants from UniProt & PMUT
VARIANTS = {
    "Glu453Ala": "A:GLU453ALA,B:GLU453ALA",   # PMUT (0.77) - top hotspot
    "Glu453Gly": "A:GLU453GLY,B:GLU453GLY",   # PMUT (0.61) - top hotspot
    "Arg569Gln": "A:ARG569GLN,B:ARG569GLN",   # UniProt - C-terminal hotspot
    "Arg443Trp": "A:ARG443TRP,B:ARG443TRP",   # PMUT (0.78) - bulky aromatic swap
    "Asn566Lys": "A:ASN566LYS,B:ASN566LYS",   # UniProt - C-terminal charge swap
    "Arg435Trp": "A:ARG435TRP,B:ARG435TRP",   # PMUT (0.78)
    "Arg449Cys": "A:ARG449CYS,B:ARG449CYS",   # PMUT (0.67)
    "Arg442Cys": "A:ARG442CYS,B:ARG442CYS",   # PMUT (0.52)
}

# ==============================================================================
# 2. ENERGY FUNCTIONS (copied from alanine_scanning.py / analysis.py so importing doesn't trigger CLI)
# ==============================================================================
import numpy as np
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NACCESS import NACCESS_atomic

def load_pdbqt(pdbqt_path, ff_params, naccess_bin):
    pdb_parser = PDBParser(PERMISSIVE=1)
    st = pdb_parser.get_structure("STR", pdbqt_path)
    for i, at in enumerate(st.get_atoms(), 1):
        at.serial_number = i
    params = [{}]
    with open(pdbqt_path) as fh:
        for line in fh:
            line = line.rstrip()
            if "TER" in line:
                continue
            params.append({"charge": line[69:76], "type": line[77:].replace(" ", "")})
    for at in st.get_atoms():
        at.xtra["atom_type"] = params[at.serial_number]["type"]
        at.xtra["charge"] = float(params[at.serial_number]["charge"])
        at.xtra["vdw"] = ff_params.at_types[at.xtra["atom_type"]]
    NACCESS_atomic(st[0], naccess_binary=naccess_bin)
    return st

def split_pdbqt_chains(pdbqt_path, chain_ids, out_path):
    with open(pdbqt_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            if line[0:6] in ("ATOM  ", "HETATM") and line[21] in chain_ids:
                fout.write(line)
    return out_path

def chain_arrays(chain):
    atoms = list(chain.get_atoms())
    xyz = np.array([at.coord for at in atoms])
    q = np.array([at.xtra["charge"] for at in atoms])
    sig = np.array([at.xtra["vdw"].sig for at in atoms])
    eps = np.array([at.xtra["vdw"].eps for at in atoms])
    fsrf = np.array([at.xtra["vdw"].fsrf for at in atoms])
    asa = np.array([float(at.xtra.get("EXP_NACCESS", 0.)) for at in atoms])
    return xyz, q, sig, eps, fsrf, asa

def pair_distances(xyz_a, xyz_b):
    d = xyz_a[:, None, :] - xyz_b[None, :, :]
    return np.sqrt((d ** 2).sum(axis=-1))

def ms_dielectric(r):
    return -8.5525 + 86.9525 / (1. + 7.7839 * np.exp(-0.3153 * r))

def elec_energy(xyz_a, q_a, xyz_b, q_b, block=500):
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        qq = q_a[i:i + block, None] * q_b[None, :]
        e += np.sum(332.16 * qq / (ms_dielectric(r) * r))
    return e

def vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b, block=500):
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        eps_ij = np.sqrt(eps_a[i:i + block, None] * eps_b[None, :])
        sig_ij = np.sqrt(sig_a[i:i + block, None] * sig_b[None, :])
        sr6 = (sig_ij / r) ** 6
        e += np.sum(4. * eps_ij * (sr6 ** 2 - sr6))
    return e

def evaluate_pdbqt(pdbqt_path, vdwprm_path, naccess_bin, ch_a, ch_b):
    ff_params = VdwParamset(vdwprm_path)
    prefix = os.path.splitext(pdbqt_path)[0]
    p_ab = split_pdbqt_chains(pdbqt_path, [ch_a, ch_b], f"{prefix}_{ch_a}{ch_b}.pdbqt")
    p_a = split_pdbqt_chains(pdbqt_path, [ch_a], f"{prefix}_{ch_a}.pdbqt")
    p_b = split_pdbqt_chains(pdbqt_path, [ch_b], f"{prefix}_{ch_b}.pdbqt")

    st = load_pdbqt(p_ab, ff_params, naccess_bin)
    st_a = load_pdbqt(p_a, ff_params, naccess_bin)
    st_b = load_pdbqt(p_b, ff_params, naccess_bin)

    xyz_a, q_a, sig_a, eps_a, fsrf_a, asa_a = chain_arrays(st[0][ch_a])
    xyz_b, q_b, sig_b, eps_b, fsrf_b, asa_b = chain_arrays(st[0][ch_b])
    _, _, _, _, fsrf_ia, asa_ia = chain_arrays(st_a[0][ch_a])
    _, _, _, _, fsrf_ib, asa_ib = chain_arrays(st_b[0][ch_b])

    e_vdw = vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b)
    e_elec = elec_energy(xyz_a, q_a, xyz_b, q_b)
    d_solv = (np.sum(fsrf_a * asa_a) + np.sum(fsrf_b * asa_b)
              - np.sum(fsrf_ia * asa_ia) - np.sum(fsrf_ib * asa_ib))
    return {"vdw": e_vdw, "elec": e_elec, "solv": d_solv, "total": e_vdw + e_elec + d_solv}

# ==============================================================================
# 3. MAIN PIPELINE
# ==============================================================================
def run_cmd(cmd_list):
    print("  $", " ".join(cmd_list))
    subprocess.run(cmd_list, check=True)

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    open(MDP_FILE, "w").close()  # Creates an empty .mdp file for gmx grompp -pp
    ch_a, ch_b = CHAINS

    print("\n=== 1. Evaluating Wild-Type Baseline ===")
    wt_energy = evaluate_pdbqt(WT_PDBQT, WT_VDWPRM, NACCESS_BIN, ch_a, ch_b)

    rows = [{
        "variant": "Wild-Type",
        "mutation": "-",
        "dG_total": round(wt_energy["total"], 3),
        "dG_vdw": round(wt_energy["vdw"], 3),
        "dG_elec": round(wt_energy["elec"], 3),
        "dG_solv": round(wt_energy["solv"], 3),
        "ddG_total": 0.0,
        "ddG_vdw": 0.0,
        "ddG_elec": 0.0,
        "ddG_solv": 0.0,
    }]

    for name, mut_spec in VARIANTS.items():
        print(f"\n=== Processing {name} ({mut_spec}) ===")
        mut_pdb = os.path.join(OUT_DIR, f"{name}.pdb")
        mut_gro = os.path.join(OUT_DIR, f"{name}.gro")
        mut_top = os.path.join(OUT_DIR, f"{name}.top")
        mut_exp_top = os.path.join(OUT_DIR, f"{name}_expanded.top")
        mut_tpr = os.path.join(OUT_DIR, f"{name}.tpr")
        mut_prefix = os.path.join(OUT_DIR, name)

        # 1. Mutate with biobb_structure_checking
        run_cmd(["check_structure", "-i", WT_PDB, "-o", mut_pdb, "mutateside", "--mut", mut_spec])

        # 2. Generate GROMACS topology & coordinates (adds hydrogens via -ignh)
        run_cmd([
            "gmx", "pdb2gmx", "-f", mut_pdb, "-o", mut_gro, "-p", mut_top,
            "-ignh", "-ff", GROMACS_FF, "-water", "tip3p"
        ])

        # 3. Expand topology with grompp -pp (required by prepare_files_from_gromacs.py)
        run_cmd([
            "gmx", "grompp", "-f", MDP_FILE, "-c", mut_gro, "-p", mut_top,
            "-pp", mut_exp_top, "-o", mut_tpr, "-maxwarn", "5"
        ])

        # 4. Export .pdbqt and .vdwprm using prepare_files_from_gromacs.py
        run_cmd([
        sys.executable, "/home/eva/bp_2026/BioPhysics/BioPhysics-master/Energy_analysis_project/prepare_files_from_gromacs.py",  # adjust relative path as needed
        mut_exp_top, mut_gro, "--output_prefix", mut_prefix
    ])

        # 5. Evaluate binding energy
        mut_energy = evaluate_pdbqt(
            f"{mut_prefix}.pdbqt", f"{mut_prefix}.vdwprm", NACCESS_BIN, ch_a, ch_b
        )

        rows.append({
            "variant": name,
            "mutation": mut_spec,
            "dG_total": round(mut_energy["total"], 3),
            "dG_vdw": round(mut_energy["vdw"], 3),
            "dG_elec": round(mut_energy["elec"], 3),
            "dG_solv": round(mut_energy["solv"], 3),
            "ddG_total": round(mut_energy["total"] - wt_energy["total"], 3),
            "ddG_vdw": round(mut_energy["vdw"] - wt_energy["vdw"], 3),
            "ddG_elec": round(mut_energy["elec"] - wt_energy["elec"], 3),
            "ddG_solv": round(mut_energy["solv"] - wt_energy["solv"], 3),
        })

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== Summary saved to {SUMMARY_CSV} ===")
    print(f"{'Variant':<12} {'dG_total':>10} {'ddG_total':>10} {'ddG_vdw':>10} {'ddG_elec':>10} {'ddG_solv':>10}")
    print("-" * 66)
    for r in rows:
        print(f"{r['variant']:<12} {r['dG_total']:10.2f} {r['ddG_total']:10.2f} "
              f"{r['ddG_vdw']:10.2f} {r['ddG_elec']:10.2f} {r['ddG_solv']:10.2f}")

if __name__ == "__main__":
    main()