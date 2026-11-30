#!/usr/bin/env python

"""
    Initial setup a structure for Energy evaluation
"""
import argparse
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


def load_pdbqt(pdbqt_path, ff_params, naccess_bin):
    """Load a PDBQT file into a Bio.PDB structure.
    Per atom, xtra holds: 'atom_type', 'charge', 'vdw' (AtomType object)
    and, after NACCESS, 'EXP_NACCESS' (absolute accessible surface, A^2)
    """
    pdb_parser = PDBParser(PERMISSIVE=1)
    print('Parsing PDB', pdbqt_path)
    st = pdb_parser.get_structure('STR', pdbqt_path)

    # Fix atom numbers when they do not start in 1
    i = 1
    for at in st.get_atoms():
        at.serial_number = i
        i += 1

    # Getting Charges and Atom type from PDBQT
    params = [{}]
    with open(pdbqt_path) as fh:
        for line in fh:
            line = line.rstrip()
            # Skip TER records from PDBQT
            if line.find('TER') != -1:
                continue
            params.append({'charge': line[69:76],
                           'type': line[77:].replace(' ', '')})

    total_charge = 0.
    for at in st.get_atoms():
        at.xtra['atom_type'] = params[at.serial_number]['type']
        at.xtra['charge'] = float(params[at.serial_number]['charge'])
        at.xtra['vdw'] = ff_params.at_types[at.xtra['atom_type']]
        total_charge += at.xtra['charge']
    print(f'Total Charge: {total_charge:8.2f}')

    # Calculating surfaces
    # Srf goes to .xtra['EXP_NACCESS'] field
    NACCESS_atomic(st[0], naccess_binary=naccess_bin)
    return st


def split_pdbqt_chain(pdbqt_path, chain_id, out_path):
    """Write to out_path only the ATOM/HETATM lines of one chain"""
    with open(pdbqt_path) as fin, open(out_path, 'w') as fout:
        for line in fin:
            if line[0:6] in ('ATOM  ', 'HETATM') and line[21] == chain_id:
                fout.write(line)
    return out_path


def chain_arrays(chain):
    """Coordinates and parameters of all atoms of a chain as numpy arrays.
       Returns xyz, q, sigma, epsilon, solvation sigma (fsrf), ASA"""
    atoms = list(chain.get_atoms())
    xyz = np.array([at.coord for at in atoms])
    q = np.array([at.xtra['charge'] for at in atoms])
    sig = np.array([at.xtra['vdw'].sig for at in atoms])
    eps = np.array([at.xtra['vdw'].eps for at in atoms])
    fsrf = np.array([at.xtra['vdw'].fsrf for at in atoms])
    # Atoms not returned by NACCESS (e.g. hydrogens) get ASA = 0, but count them
    # Biopython stores EXP_NACCESS as a string (e.g. '  10.121'), so convert it
    asa = np.array([float(at.xtra.get('EXP_NACCESS', 0.)) for at in atoms])
    missing = [at for at in atoms if 'EXP_NACCESS' not in at.xtra]
    if missing:
        elements = ', '.join(sorted({at.element for at in missing}))
        print(f'WARNING: chain {chain.id}: {len(missing)} atoms without NACCESS '
              f'surface (elements: {elements})')
    return xyz, q, sig, eps, fsrf, asa


def pair_distances(xyz_a, xyz_b):
    """Matrix of distances r_ij (A), shape (len(xyz_a), len(xyz_b))"""
    d = xyz_a[:, None, :] - xyz_b[None, :, :]
    return np.sqrt((d ** 2).sum(axis=-1))


def ms_dielectric(r):
    """Mehler-Solmajer distance dependent dielectric
       er = A + B / (1 + k exp(-lambda_B * r)),  A = -8.5525, B = eps0 - A
       (equivalent to 86.9525 / (1 + 7.7839 exp(-0.3153 r)) - 8.5525)"""
    A = -8.5525
    B = 86.9525
    lambda_B = 0.3153
    k = 7.7839
    return A + B / (1. + k * np.exp(-lambda_B * r))


def elec_energy(xyz_a, q_a, xyz_b, q_b, block=500):
    """E_elec = sum_ij 332.16 * qi * qj / (er(rij) * rij)   [kcal/mol]
       Atoms of A are processed in blocks to limit memory usage"""
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        qq = q_a[i:i + block, None] * q_b[None, :]
        e += np.sum(332.16 * qq / (ms_dielectric(r) * r))
    return e


def vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b, block=500):
    """E_vdw = sum_ij 4 eps_ij [ (sig_ij/rij)^12 - (sig_ij/rij)^6 ]
       Combination rules (Good-Hope):
           sig_ij = sqrt(sig_i * sig_j) ;  eps_ij = sqrt(eps_i * eps_j)"""
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        sig_ij = np.sqrt(sig_a[i:i + block, None] * sig_b[None, :])
        eps_ij = np.sqrt(eps_a[i:i + block, None] * eps_b[None, :])
        sr6 = (sig_ij / r) ** 6
        e += np.sum(4. * eps_ij * (sr6 ** 2 - sr6))
    return e


def solvation_energy(fsrf, asa):
    """dG_solv = sum_i sigma_i * ASA_i   [kcal/mol]
       sigma_i = solvation parameter of the atom type (fsrf), ASA_i = accessible
       surface of atom i from NACCESS (A^2). All atoms are included."""
    return np.sum(fsrf * asa)


def interaction_energy(st, st_a, st_b, ch_a, ch_b):
    """Binding energy between chains ch_a and ch_b of the complex:
         E_vdw, E_elec : inter-chain terms evaluated in the complex
         dG_solv       : G_solv(complex) - G_solv(A isolated) - G_solv(B isolated)
         dG_bind       = E_vdw + E_elec + dG_solv
       st   : complex, st_a / st_b : isolated chains (own NACCESS run)"""
    # Chains inside the complex
    xyz_a, q_a, sig_a, eps_a, fsrf_a, asa_a = chain_arrays(st[0][ch_a])
    xyz_b, q_b, sig_b, eps_b, fsrf_b, asa_b = chain_arrays(st[0][ch_b])

    # Inter-chain terms
    e_vdw = vdw_energy(xyz_a, sig_a, eps_a, xyz_b, sig_b, eps_b)
    e_elec = elec_energy(xyz_a, q_a, xyz_b, q_b)

    # Solvation: complex minus isolated chains
    g_complex = solvation_energy(fsrf_a, asa_a) + solvation_energy(fsrf_b, asa_b)
    _, _, _, _, fsrf_ia, asa_ia = chain_arrays(st_a[0][ch_a])
    _, _, _, _, fsrf_ib, asa_ib = chain_arrays(st_b[0][ch_b])
    g_a = solvation_energy(fsrf_ia, asa_ia)
    g_b = solvation_energy(fsrf_ib, asa_ib)
    d_solv = g_complex - g_a - g_b

    d_bind = e_vdw + e_elec + d_solv

    print(f'\nInteraction energy chains {ch_a}-{ch_b} (kcal/mol)')
    print(f'  Van der Waals:             {e_vdw:10.2f}')
    print(f'  Electrostatic (M-S):       {e_elec:10.2f}')
    print(f'  Solvation complex:         {g_complex:10.2f}')
    print(f'  Solvation chain {ch_a}:         {g_a:10.2f}')
    print(f'  Solvation chain {ch_b}:         {g_b:10.2f}')
    print(f'  Delta Solvation:           {d_solv:10.2f}')
    print(f'  Total (binding):           {d_bind:10.2f}')
    return {'vdw': e_vdw, 'elec': e_elec, 'solv': d_solv, 'total': d_bind}


parser = argparse.ArgumentParser(
    prog='structure_setup',
    description='basic structure setup'
)

parser.add_argument(
    '--naccess',
    action='store',
    dest='naccess_bin',
    default=os.path.dirname(os.path.abspath(__file__)) + '/soft/NACCESS/naccess',
    help='Vdw parameters'
)
parser.add_argument(
    '--vdw',
    action='store',
    dest='vdwprm_file',
    default=os.path.dirname(os.path.abspath(__file__)) + '/data/vdwprm',
    help='Vdw parameters'
)
parser.add_argument(
    '--chains',
    action='store',
    dest='chains',
    nargs=2,
    default=['A', 'B'],
    help='Chain ids to evaluate the interaction between'
)

parser.add_argument('pdbqt_file', help='Input PDBQT', type=open)

args = parser.parse_args()

print("PDBQT File:", args.pdbqt_file.name)
print("Parameters File:", args.vdwprm_file)

# loading VdW parameters
ff_params = VdwParamset(args.vdwprm_file)

# complex
pdbqt_path = args.pdbqt_file.name
args.pdbqt_file.close()
st = load_pdbqt(pdbqt_path, ff_params, args.naccess_bin)

# Simple Example Test for atom fields.
# Choose one atom from the PDB file. st[model][chain_id][res_number][atom_name]
print(vars(st[0]['A'][57]['N']))
print(vars(st[0]['A'][57]['N'].xtra['vdw']))

# Step 10: isolated chains (separate PDBQT files, separate NACCESS runs)
ch_a, ch_b = args.chains
prefix = os.path.splitext(pdbqt_path)[0]
pdbqt_a = split_pdbqt_chain(pdbqt_path, ch_a, f'{prefix}_{ch_a}.pdbqt')
pdbqt_b = split_pdbqt_chain(pdbqt_path, ch_b, f'{prefix}_{ch_b}.pdbqt')
st_a = load_pdbqt(pdbqt_a, ff_params, args.naccess_bin)
st_b = load_pdbqt(pdbqt_b, ff_params, args.naccess_bin)

interaction_energy(st, st_a, st_b, ch_a, ch_b)
