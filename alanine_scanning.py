#!/usr/bin/env python

"""
Computational Alanine Scanning Mutagenesis for Protein-Protein Interfaces.
Tailored to use the exact energy functions and data structures from analysis.py.
"""
import argparse
import csv
import os
import sys
import numpy as np

from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NACCESS import NACCESS_atomic

# forcefield.py is looked for next to this script and in ../NACCESS
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, '..', 'NACCESS'))
sys.path.insert(0, _here)
from forcefield import VdwParamset

# Atoms preserved when mutating any residue (except GLY/ALA) to Alanine
ALA_ATOMS = {
    'N', 'CA', 'C', 'O', 'OXT',      # Heavy backbone
    'H', 'H1', 'H2', 'H3', 'HA',     # Backbone hydrogens
    'CB', 'HB', 'HB1', 'HB2', 'HB3'  # Beta-carbon and its hydrogens
}


def load_pdbqt(pdbqt_path, ff_params, naccess_bin):
    """Load a PDBQT file into a Bio.PDB structure and run NACCESS."""
    pdb_parser = PDBParser(PERMISSIVE=1)
    print('Parsing PDB', pdbqt_path)
    st = pdb_parser.get_structure('STR', pdbqt_path)

    i = 1
    for at in st.get_atoms():
        at.serial_number = i
        i += 1

    params = [{}]
    with open(pdbqt_path) as fh:
        for line in fh:
            line = line.rstrip()
            if line.find('TER') != -1:
                continue
            params.append({'charge': line[69:76],
                           'type': line[77:].replace(' ', '')})

    for at in st.get_atoms():
        at.xtra['atom_type'] = params[at.serial_number]['type']
        at.xtra['charge'] = float(params[at.serial_number]['charge'])
        at.xtra['vdw'] = ff_params.at_types[at.xtra['atom_type']]

    NACCESS_atomic(st[0], naccess_binary=naccess_bin)
    return st


def split_pdbqt_chain(pdbqt_path, chain_id, out_path):
    """Write to out_path only the ATOM/HETATM lines of one chain."""
    with open(pdbqt_path) as fin, open(out_path, 'w') as fout:
        for line in fin:
            if line[0:6] in ('ATOM  ', 'HETATM') and line[21] == chain_id:
                fout.write(line)
    return out_path


def atoms_to_arrays(atoms):
    """Convert a list of Bio.PDB Atom objects into numpy arrays for energy evaluation."""
    xyz = np.array([at.coord for at in atoms])
    q = np.array([at.xtra['charge'] for at in atoms])
    sig = np.array([at.xtra['vdw'].sig for at in atoms])
    eps = np.array([at.xtra['vdw'].eps for at in atoms])
    fsrf = np.array([at.xtra['vdw'].fsrf for at in atoms])
    asa = np.array([float(at.xtra.get('EXP_NACCESS', 0.)) for at in atoms])
    return xyz, q, sig, eps, fsrf, asa


def pair_distances(xyz_a, xyz_b):
    """Matrix of distances r_ij (A), shape (len(xyz_a), len(xyz_b))."""
    d = xyz_a[:, None, :] - xyz_b[None, :, :]
    return np.sqrt((d ** 2).sum(axis=-1))


def ms_dielectric(r):
    """Mehler-Solmajer distance dependent dielectric."""
    A = -8.5525
    B = 86.9525
    lambda_B = 0.3153
    k = 7.7839
    return A + B / (1. + k * np.exp(-lambda_B * r))


def elec_energy(xyz_a, q_a, xyz_b, q_b, block=500):
    """Electrostatic interaction energy [kcal/mol]."""
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        qq = q_a[i:i + block, None] * q_b[None, :]
        e += np.sum(332.16 * qq / (ms_dielectric(r) * r))
    return e


def vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b, block=500):
    """Van der Waals interaction energy [kcal/mol]."""
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        sig_ij = np.sqrt(sig_a[i:i + block, None] * sig_b[None, :])
        eps_ij = np.sqrt(eps_a[i:i + block, None] * eps_b[None, :])
        sr6 = (sig_ij / r) ** 6
        e += np.sum(4. * eps_ij * (sr6 ** 2 - sr6))
    return e


def solvation_energy(fsrf, asa):
    """Solvation free energy [kcal/mol]."""
    return np.sum(fsrf * asa)


# Residue pairs (residue number in chain A, residue number in chain B) whose direct
# vdw + elec energy is left out of every energy (wild type and mutants), e.g. a clash
# present in the crystal structure. Set from --exclude_pairs.
EXCLUDE_PAIRS = []


def find_clash_pairs(atoms_a, atoms_b, clash_hh, clash_heavy, block=500):
    """Residue pairs (resnum in A, resnum in B) with two hydrogens closer than clash_hh or two
    heavy atoms closer than clash_heavy (clashes of the model, see analysis.py --clash_hh)."""
    xyz_a = np.array([at.coord for at in atoms_a]); xyz_b = np.array([at.coord for at in atoms_b])
    h_a = np.array([at.xtra['atom_type'].startswith('H') for at in atoms_a])
    h_b = np.array([at.xtra['atom_type'].startswith('H') for at in atoms_b])
    pairs = set()
    for i0 in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i0:i0 + block], xyz_b)
        hh = h_a[i0:i0 + block, None] & h_b[None, :]
        heavy = ~h_a[i0:i0 + block, None] & ~h_b[None, :]
        bad = (hh & (r < clash_hh)) | (heavy & (r < clash_heavy))
        for i, j in zip(*np.where(bad)):
            pairs.add((atoms_a[i0 + i].get_parent().id[1], atoms_b[j].get_parent().id[1]))
    return sorted(pairs)


def excluded_pair_energy(atoms_a, atoms_b):
    """vdw and elec energy between the atoms still present (after a mutation) of
    the excluded residue pairs, to be subtracted from the chain A - chain B energy."""
    e_vdw = e_elec = 0.
    for resnum_a, resnum_b in EXCLUDE_PAIRS:
        sel_a = [at for at in atoms_a if at.get_parent().id[1] == resnum_a]
        sel_b = [at for at in atoms_b if at.get_parent().id[1] == resnum_b]
        if not sel_a or not sel_b:
            continue
        xyz_a, q_a, sig_a, eps_a, _, _ = atoms_to_arrays(sel_a)
        xyz_b, q_b, sig_b, eps_b, _, _ = atoms_to_arrays(sel_b)
        e_vdw += vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b)
        e_elec += elec_energy(xyz_a, q_a, xyz_b, q_b)
    return e_vdw, e_elec


def compute_binding_energy(atoms_a, atoms_b, atoms_ia, atoms_ib):
    """
    Compute dG_bind = E_vdw + E_elec + dG_solv from filtered atom lists.
    atoms_a, atoms_b   : atoms of chains A and B in the complex
    atoms_ia, atoms_ib : atoms of isolated chains A and B
    """
    xyz_a, q_a, sig_a, eps_a, fsrf_a, asa_a = atoms_to_arrays(atoms_a)
    xyz_b, q_b, sig_b, eps_b, fsrf_b, asa_b = atoms_to_arrays(atoms_b)

    e_vdw = vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b)
    e_elec = elec_energy(xyz_a, q_a, xyz_b, q_b)
    if EXCLUDE_PAIRS:
        x_vdw, x_elec = excluded_pair_energy(atoms_a, atoms_b)
        e_vdw -= x_vdw
        e_elec -= x_elec

    g_complex = solvation_energy(fsrf_a, asa_a) + solvation_energy(fsrf_b, asa_b)
    _, _, _, _, fsrf_ia, asa_ia = atoms_to_arrays(atoms_ia)
    _, _, _, _, fsrf_ib, asa_ib = atoms_to_arrays(atoms_ib)
    g_a = solvation_energy(fsrf_ia, asa_ia)
    g_b = solvation_energy(fsrf_ib, asa_ib)
    d_solv = g_complex - g_a - g_b

    total = e_vdw + e_elec + d_solv
    return {'vdw': e_vdw, 'elec': e_elec, 'solv': d_solv, 'total': total}


def get_interface_residues(chain_a, chain_b, cutoff=5.0):
    """
    Identify interface residues as those having at least one heavy atom within
    `cutoff` Angstroms of any heavy atom in the partner chain.
    """
    atoms_a = [at for at in chain_a.get_atoms() if at.element != 'H']
    atoms_b = [at for at in chain_b.get_atoms() if at.element != 'H']

    xyz_a = np.array([at.coord for at in atoms_a])
    xyz_b = np.array([at.coord for at in atoms_b])
    dist_mat = pair_distances(xyz_a, xyz_b)

    idx_a, idx_b = np.where(dist_mat <= cutoff)
    res_a = sorted({atoms_a[i].get_parent() for i in idx_a}, key=lambda r: r.id[1])
    res_b = sorted({atoms_b[j].get_parent() for j in idx_b}, key=lambda r: r.id[1])
    return res_a, res_b


def alanine_scanning(st, st_a, st_b, ch_a, ch_b, cutoff=5.0):
    """
    Perform computational Alanine scanning on all interface residues of ch_a and ch_b.
    """
    atoms_a = list(st[0][ch_a].get_atoms())
    atoms_b = list(st[0][ch_b].get_atoms())
    atoms_ia = list(st_a[0][ch_a].get_atoms())
    atoms_ib = list(st_b[0][ch_b].get_atoms())

    # Wild-type energy
    wt_energy = compute_binding_energy(atoms_a, atoms_b, atoms_ia, atoms_ib)
    dg_wt = wt_energy['total']
    print(f"\nWild-Type Binding Energy (dG_wt): {dg_wt:.2f} kcal/mol")

    int_res_a, int_res_b = get_interface_residues(st[0][ch_a], st[0][ch_b], cutoff=cutoff)
    results = []

    print(f"\n{'Residue':<12} {'ddG_total':>10} {'ddG_vdw':>10} {'ddG_elec':>10} {'ddG_solv':>10}")
    print("-" * 56)

    def filter_for_ala(atom_list, target_res_id):
        return [
            at for at in atom_list
            if at.get_parent().id != target_res_id or at.get_name().strip() in ALA_ATOMS
        ]

    # Scan Chain A
    for res in int_res_a:
        resname = res.get_resname().strip()
        if resname in ('ALA', 'GLY'):
            continue
        mut_a = filter_for_ala(atoms_a, res.id)
        mut_ia = filter_for_ala(atoms_ia, res.id)
        mut_energy = compute_binding_energy(mut_a, atoms_b, mut_ia, atoms_ib)

        ddg = mut_energy['total'] - dg_wt
        ddg_vdw = mut_energy['vdw'] - wt_energy['vdw']
        ddg_elec = mut_energy['elec'] - wt_energy['elec']
        ddg_solv = mut_energy['solv'] - wt_energy['solv']

        label = f"{ch_a}:{resname}{res.id[1]}"
        print(f"{label:<12} {ddg:10.2f} {ddg_vdw:10.2f} {ddg_elec:10.2f} {ddg_solv:10.2f}")
        results.append({
            'label': label, 'chain': ch_a, 'resnum': res.id[1], 'resname': resname,
            'ddg': ddg, 'ddg_vdw': ddg_vdw, 'ddg_elec': ddg_elec, 'ddg_solv': ddg_solv
        })

    # Scan Chain B
    for res in int_res_b:
        resname = res.get_resname().strip()
        if resname in ('ALA', 'GLY'):
            continue
        mut_b = filter_for_ala(atoms_b, res.id)
        mut_ib = filter_for_ala(atoms_ib, res.id)
        mut_energy = compute_binding_energy(atoms_a, mut_b, atoms_ia, mut_ib)

        ddg = mut_energy['total'] - dg_wt
        ddg_vdw = mut_energy['vdw'] - wt_energy['vdw']
        ddg_elec = mut_energy['elec'] - wt_energy['elec']
        ddg_solv = mut_energy['solv'] - wt_energy['solv']

        label = f"{ch_b}:{resname}{res.id[1]}"
        print(f"{label:<12} {ddg:10.2f} {ddg_vdw:10.2f} {ddg_elec:10.2f} {ddg_solv:10.2f}")
        results.append({
            'label': label, 'chain': ch_b, 'resnum': res.id[1], 'resname': resname,
            'ddg': ddg, 'ddg_vdw': ddg_vdw, 'ddg_elec': ddg_elec, 'ddg_solv': ddg_solv
        })

    return dg_wt, results


def atom_pair_sums(xyz_a, q_a, sig_a, eps_a, xyz_b, q_b, sig_b, eps_b, block=500):
    """Energy of every atom with all the atoms of the other chain:
       returns vdw_a, elec_a (one value per atom of A) and vdw_b, elec_b (per atom of B).
       Removing an atom removes exactly these terms from the A-B energy, so each
       Ala mutation needs no new pair calculation."""
    vdw_a = np.zeros(len(xyz_a)); elec_a = np.zeros(len(xyz_a))
    vdw_b = np.zeros(len(xyz_b)); elec_b = np.zeros(len(xyz_b))
    for i in range(0, len(xyz_a), block):
        sl = slice(i, i + block)
        r = pair_distances(xyz_a[sl], xyz_b)
        sig_ij = np.sqrt(sig_a[sl, None] * sig_b[None, :])
        eps_ij = np.sqrt(eps_a[sl, None] * eps_b[None, :])
        sr6 = (sig_ij / r) ** 6
        e_v = 4. * eps_ij * (sr6 ** 2 - sr6)
        e_e = 332.16 * (q_a[sl, None] * q_b[None, :]) / (ms_dielectric(r) * r)
        vdw_a[sl] = e_v.sum(axis=1); elec_a[sl] = e_e.sum(axis=1)
        vdw_b += e_v.sum(axis=0); elec_b += e_e.sum(axis=0)
    return vdw_a, elec_a, vdw_b, elec_b


def alanine_scanning_fast(st, st_a, st_b, ch_a, ch_b, cutoff=5.0):
    """Same result as alanine_scanning (checked residue by residue with --full), much faster:
       the energy of the mutant is the wild type energy minus the terms of the removed atoms
         dE_vdw, dE_elec : sum of the atom - other chain energies of the removed atoms
         dG_solv         : - sum_removed fsrf * ASA(complex) + sum_removed fsrf * ASA(isolated chain)
       (ASA values are those of the wild type, as in alanine_scanning)."""
    atoms_a = list(st[0][ch_a].get_atoms())
    atoms_b = list(st[0][ch_b].get_atoms())
    atoms_ia = list(st_a[0][ch_a].get_atoms())
    atoms_ib = list(st_b[0][ch_b].get_atoms())
    wt = compute_binding_energy(atoms_a, atoms_b, atoms_ia, atoms_ib)     # includes EXCLUDE_PAIRS
    dg_wt = wt['total']
    print(f"\nWild-Type Binding Energy (dG_wt): {dg_wt:.2f} kcal/mol")

    xyz_a, q_a, sig_a, eps_a, fsrf_a, asa_a = atoms_to_arrays(atoms_a)
    xyz_b, q_b, sig_b, eps_b, fsrf_b, asa_b = atoms_to_arrays(atoms_b)
    _, _, _, _, _, asa_ia = atoms_to_arrays(atoms_ia)
    _, _, _, _, _, asa_ib = atoms_to_arrays(atoms_ib)
    vdw_a, elec_a, vdw_b, elec_b = atom_pair_sums(xyz_a, q_a, sig_a, eps_a, xyz_b, q_b, sig_b, eps_b)
    x_vdw0, x_elec0 = excluded_pair_energy(atoms_a, atoms_b) if EXCLUDE_PAIRS else (0., 0.)

    int_res_a, int_res_b = get_interface_residues(st[0][ch_a], st[0][ch_b], cutoff=cutoff)
    results = []
    print(f"\n{'Residue':<12} {'ddG_total':>10} {'ddG_vdw':>10} {'ddG_elec':>10} {'ddG_solv':>10}")
    print("-" * 56)

    for chain, int_res, atoms, atoms_i, vdw_at, elec_at, fsrf, asa, asa_i in (
            (ch_a, int_res_a, atoms_a, atoms_ia, vdw_a, elec_a, fsrf_a, asa_a, asa_ia),
            (ch_b, int_res_b, atoms_b, atoms_ib, vdw_b, elec_b, fsrf_b, asa_b, asa_ib)):
        for res in int_res:
            resname = res.get_resname().strip()
            if resname in ('ALA', 'GLY'):
                continue
            removed = np.array([at.get_parent().id == res.id and at.get_name().strip() not in ALA_ATOMS
                                for at in atoms])
            d_vdw = -vdw_at[removed].sum()
            d_elec = -elec_at[removed].sum()
            d_solv = -np.sum(fsrf[removed] * asa[removed]) + np.sum(fsrf[removed] * asa_i[removed])
            if EXCLUDE_PAIRS:      # the excluded pair is taken out of the mutant as well
                keep = [at for at, rm in zip(atoms, removed) if not rm]
                if chain == ch_a:
                    x_vdw, x_elec = excluded_pair_energy(keep, atoms_b)
                else:
                    x_vdw, x_elec = excluded_pair_energy(atoms_a, keep)
                d_vdw += x_vdw0 - x_vdw
                d_elec += x_elec0 - x_elec
            ddg = d_vdw + d_elec + d_solv
            label = f"{chain}:{resname}{res.id[1]}"
            print(f"{label:<12} {ddg:10.2f} {d_vdw:10.2f} {d_elec:10.2f} {d_solv:10.2f}")
            results.append({
                'label': label, 'chain': chain, 'resnum': res.id[1], 'resname': resname,
                'ddg': ddg, 'ddg_vdw': d_vdw, 'ddg_elec': d_elec, 'ddg_solv': d_solv
            })
    return dg_wt, results


def save_csv(results, out_csv='alanine_scanning.csv'):
    """Save results to CSV so they can be plotted even if matplotlib is not installed."""
    if not results:
        return
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved results table to {out_csv}")


def plot_alanine_scanning(results, out_plot='alanine_scanning.png', hotspot_cutoff=2.0):
    """Plot ddG for each interface residue and highlight stabilizing hot spots."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("\nWARNING: 'matplotlib' is not installed in this conda environment.")
        print("Install it with:  conda install matplotlib  (or: pip install matplotlib)")
        print("Skipping plot generation; results are saved in the CSV file.")
        return

    labels = [r['label'] for r in results]
    ddgs = [r['ddg'] for r in results]

    colors = []
    for val in ddgs:
        if val >= hotspot_cutoff:
            colors.append('#d62728')  # Red: Hot spot (strong destabilization upon Ala mutation)
        elif val > 0.5:
            colors.append('#1f77b4')  # Blue: Moderately stabilizing wild-type residue
        else:
            colors.append('#7f7f7f')  # Gray: Neutral or unfavorable wild-type residue

    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.45), 6))
    ax.bar(labels, ddgs, color=colors, edgecolor='black', linewidth=0.7)

    ax.axhline(0, color='black', linewidth=1.0)
    ax.axhline(hotspot_cutoff, color='#d62728', linestyle='--', linewidth=1.2,
               label=f'Hot-spot threshold (+{hotspot_cutoff:.1f} kcal/mol)')

    legend_elements = [
        Patch(facecolor='#d62728', edgecolor='black', label=rf'Hot spot ($\Delta\Delta G \geq {hotspot_cutoff}$ kcal/mol)'),
        Patch(facecolor='#1f77b4', edgecolor='black', label=r'Moderate contributor ($0.5 < \Delta\Delta G < 2.0$)'),
        Patch(facecolor='#7f7f7f', edgecolor='black', label=r'Neutral / Unfavorable ($\Delta\Delta G \leq 0.5$)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    ax.set_ylabel(r'$\Delta\Delta G_{\mathrm{binding}} = \Delta G_{\mathrm{mut}} - \Delta G_{\mathrm{wt}}$ (kcal/mol)', fontsize=11)
    ax.set_xlabel('Interface Residue', fontsize=11)
    ax.set_title('Computational Alanine Scanning Mutagenesis', fontsize=13, fontweight='bold')
    plt.xticks(rotation=65, ha='right', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_plot, dpi=300)
    print(f"Saved plot to {out_plot}")
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='alanine_scanning',
        description='Computational Alanine Scanning Mutagenesis on a protein complex'
    )
    parser.add_argument(
        '--naccess',
        dest='naccess_bin',
        default=os.path.join(_here, 'soft/NACCESS/naccess'),
        help='Path to NACCESS binary'
    )
    parser.add_argument(
        '--vdw',
        dest='vdwprm_file',
        default=os.path.join(_here, 'data/vdwprm'),
        help='VdW parameters file'
    )
    parser.add_argument(
        '--chains',
        dest='chains',
        nargs=2,
        default=['A', 'B'],
        help='Chain IDs to evaluate the interaction between'
    )
    parser.add_argument(
        '--cutoff',
        dest='cutoff',
        type=float,
        default=5.0,
        help='Heavy-atom distance cutoff (Angstroms) to define interface residues (default: 5.0)'
    )
    parser.add_argument(
        '--hotspot',
        dest='hotspot',
        type=float,
        default=2.0,
        help='ddG threshold (kcal/mol) to highlight hot-spot residues (default: 2.0)'
    )
    parser.add_argument(
        '--out',
        dest='out_plot',
        default='alanine_scanning.png',
        help='Output filename for the bar plot'
    )
    parser.add_argument(
        '--exclude_pairs',
        dest='exclude_pairs',
        nargs='*',
        default=[],
        help='Residue pairs chainA_resnum:chainB_resnum (e.g. 442:442) whose direct vdw + elec '
             'energy is left out of all energies (e.g. a clash present in the crystal structure)'
    )
    parser.add_argument('--clash_hh', dest='clash_hh', type=float, default=0.,
                        help='H...H distance (A) below which a residue pair is excluded as a model clash (0 = off)')
    parser.add_argument('--clash_heavy', dest='clash_heavy', type=float, default=0.,
                        help='heavy atom distance (A) below which a residue pair is excluded as a model clash (0 = off)')
    parser.add_argument(
        '--full',
        dest='full',
        action='store_true',
        help='Recompute the whole energy for every mutant (slow); default: equivalent incremental calculation'
    )
    parser.add_argument('pdbqt_file', help='Input PDBQT file (only the two chains to analyse)')

    args = parser.parse_args()

    ff_params = VdwParamset(args.vdwprm_file)
    EXCLUDE_PAIRS.extend(tuple(int(x) for x in p.split(':')) for p in args.exclude_pairs)
    pdbqt_path = args.pdbqt_file
    st = load_pdbqt(pdbqt_path, ff_params, args.naccess_bin)

    ch_a, ch_b = args.chains
    if args.clash_hh > 0 or args.clash_heavy > 0:
        clashes = find_clash_pairs(list(st[0][ch_a].get_atoms()), list(st[0][ch_b].get_atoms()),
                                   args.clash_hh, args.clash_heavy)
        print(f'Residue pairs excluded as clashes (chain {ch_a} resnum, chain {ch_b} resnum): {clashes}')
        EXCLUDE_PAIRS.extend(p for p in clashes if p not in EXCLUDE_PAIRS)
    prefix = os.path.splitext(pdbqt_path)[0]
    pdbqt_a = split_pdbqt_chain(pdbqt_path, ch_a, f'{prefix}_{ch_a}.pdbqt')
    pdbqt_b = split_pdbqt_chain(pdbqt_path, ch_b, f'{prefix}_{ch_b}.pdbqt')
    st_a = load_pdbqt(pdbqt_a, ff_params, args.naccess_bin)
    st_b = load_pdbqt(pdbqt_b, ff_params, args.naccess_bin)

    scan = alanine_scanning if args.full else alanine_scanning_fast
    _, scan_results = scan(st, st_a, st_b, ch_a, ch_b, cutoff=args.cutoff)
    save_csv(scan_results, out_csv=os.path.splitext(args.out_plot)[0] + '.csv')
    plot_alanine_scanning(scan_results, out_plot=args.out_plot, hotspot_cutoff=args.hotspot)