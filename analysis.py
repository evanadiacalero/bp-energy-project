#!/usr/bin/env python

"""
    Initial setup a structure for Energy evaluation
"""
import argparse
import os

from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.NACCESS import NACCESS_atomic
from Energy_analysis_project.NACCESS.forcefield import VdwParamset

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
    asa = np.array([at.xtra.get('EXP_NACCESS', 0.) for at in atoms])
    n_missing = sum('EXP_NACCESS' not in at.xtra for at in atoms)
    if n_missing:
        print(f'WARNING: chain {chain.id}: {n_missing} atoms without NACCESS surface')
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
       Combination rules (Lorentz-Berthelot):
           sig_ij = (sig_i + sig_j) / 2 ;  eps_ij = sqrt(eps_i * eps_j)"""
    e = 0.
    for i in range(0, len(xyz_a), block):
        r = pair_distances(xyz_a[i:i + block], xyz_b)
        sig_ij = 0.5 * (sig_a[i:i + block, None] + sig_b[None, :])
        eps_ij = np.sqrt(eps_a[i:i + block, None] * eps_b[None, :])
        sr6 = (sig_ij / r) ** 6
        e += np.sum(4. * eps_ij * (sr6 ** 2 - sr6))
    return e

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
