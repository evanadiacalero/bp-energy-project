#!/usr/bin/env python

"""
    Strategy step 4: the same analysis with FoldX, to be compared with our own energy function.

    For the chains of one interface (e.g. A and B):
      1. RepairPDB on the dimer (only the two chains are kept in the FoldX input)
      2. AnalyseComplex  -> interaction energy of the wild type
      3. for every mutation: BuildModel (mutant and wild type models) followed by AnalyseComplex of
         both models.  ddG_bind(FoldX) = IE(mutant) - IE(wild type rebuilt in the same run)
         (negative IE = favourable, as in our energies, so positive ddG = the mutation weakens the binding)
    The mutations are
      --ala_csv   every residue of the table of alanine_scanning.py (one chain at a time), and/or
      --variants  the PKLR variants, written as in run_step5_gromacs.py, e.g. A:GLU453ALA,B:GLU453ALA
                  (several variants separated by spaces; the residues of the list are changed together)

    CALL python3 run_foldx.py --foldx /path/to/foldx_binary --pdb 2vgb_fixed.pdb --chains A B \
         --ala_csv results_7A/alanine_scanning/alanine_scanning_AB_7A.csv --out foldx_AB
    Add --dry_run to print the FoldX commands without running them.
    FoldX needs a (free academic) licence from https://foldxsuite.crg.eu and its rotabase.txt, which
    is looked for next to the binary.
"""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys

AA3TO1 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
          'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
          'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}


def keep_chains(pdb_in, chains, pdb_out):
    """Write to pdb_out only the ATOM lines of the given chains (heteroatoms are removed)"""
    with open(pdb_in) as fin, open(pdb_out, 'w') as fout:
        for line in fin:
            if line.startswith('ATOM') and line[21] in chains:
                fout.write(line)
            elif line.startswith('TER'):
                fout.write(line)
        fout.write('END\n')


def foldx_token(spec):
    """'A:GLU453ALA' -> 'EA453A' (FoldX: wild type, chain, number, mutant)"""
    chain, rest = spec.split(':')
    wt, num, mut = rest[:3].upper(), rest[3:-3], rest[-3:].upper()
    return f'{AA3TO1[wt]}{chain}{num}{AA3TO1[mut]}'


def run(cmd, cwd, dry):
    print('  $', ' '.join(cmd))
    if not dry:
        subprocess.run(cmd, cwd=cwd, check=True, stdout=subprocess.DEVNULL)


def read_interaction_energy(fxout):
    """Interaction energy from an Interaction_*_AC.fxout file of AnalyseComplex:
       the first line after the header that contains the column 'Interaction Energy'"""
    header, value = None, None
    with open(fxout) as fh:
        for line in fh:
            cols = line.rstrip('\n').split('\t')
            if header is None:
                if any('Interaction Energy' in c for c in cols):
                    header = cols
                continue
            if len(cols) >= len(header) - 1 and cols[0].strip():
                value = float(cols[[i for i, c in enumerate(header) if 'Interaction Energy' in c][0]])
                break
    if value is None:
        raise ValueError(f'No interaction energy found in {fxout}')
    return value


def analyse_complex(foldx, pdb_name, chains, workdir, dry):
    """Interaction energy between the chains of a pdb file that is in workdir"""
    for old in glob.glob(os.path.join(workdir, 'Interaction_*_AC.fxout')):
        os.remove(old)                              # make sure that we read the new result
    run([foldx, '--command=AnalyseComplex', f'--pdb={pdb_name}',
         f'--analyseComplexChains={",".join(chains)}'], workdir, dry)
    if dry:
        return float('nan')
    return read_interaction_energy(glob.glob(os.path.join(workdir, 'Interaction_*_AC.fxout'))[0])


def mutation_ddg(foldx, repaired, label, tokens, chains, out_dir, dry):
    """ddG_bind of one mutation (tokens = list of FoldX mutations done together)"""
    wd = os.path.join(out_dir, 'runs', label.replace(':', '_').replace(',', '_'))
    os.makedirs(wd, exist_ok=True)
    if not dry:
        shutil.copy(repaired, wd)
        shutil.copy(os.path.join(out_dir, 'rotabase.txt'), wd)
    with open(os.path.join(wd, 'individual_list.txt'), 'w') as fh:
        fh.write(','.join(tokens) + ';\n')
    base = os.path.splitext(os.path.basename(repaired))[0]
    run([foldx, '--command=BuildModel', f'--pdb={base}.pdb', '--mutant-file=individual_list.txt',
         '--numberOfRuns=1'], wd, dry)
    ie_mut = analyse_complex(foldx, f'{base}_1.pdb', chains, wd, dry)
    ie_wt = analyse_complex(foldx, f'WT_{base}_1.pdb', chains, wd, dry)
    return ie_mut - ie_wt, ie_mut, ie_wt


parser = argparse.ArgumentParser(prog='run_foldx', description='FoldX interface analysis (Step 4)')
parser.add_argument('--foldx', required=True, help='FoldX executable')
parser.add_argument('--pdb', required=True, help='Fixed PDB of the structure (e.g. 2vgb_fixed.pdb)')
parser.add_argument('--chains', nargs=2, default=['A', 'B'], help='chains of the interface')
parser.add_argument('--ala_csv', help='table of alanine_scanning.py: every residue is mutated to Ala')
parser.add_argument('--variants', nargs='*', default=[],
                    help='variants, e.g. A:GLU453ALA,B:GLU453ALA')
parser.add_argument('--out', default='foldx_out', help='output folder')
parser.add_argument('--dry_run', action='store_true', help='only print the FoldX commands')
args = parser.parse_args()

os.makedirs(args.out, exist_ok=True)
foldx = os.path.abspath(args.foldx)
rotabase = os.path.join(os.path.dirname(foldx), 'rotabase.txt')
if os.path.exists(rotabase):
    shutil.copy(rotabase, args.out)
elif not args.dry_run:
    sys.exit(f'rotabase.txt not found next to {foldx}')
else:
    open(os.path.join(args.out, 'rotabase.txt'), 'w').close()

name = f'dimer_{"".join(args.chains)}'
dimer = os.path.join(args.out, f'{name}.pdb')
keep_chains(args.pdb, args.chains, dimer)

print('== RepairPDB')
run([foldx, '--command=RepairPDB', f'--pdb={name}.pdb'], args.out, args.dry_run)
repaired = os.path.join(args.out, f'{name}_Repair.pdb')

print('== Wild type')
ie_wt = analyse_complex(foldx, f'{name}_Repair.pdb', args.chains, args.out, args.dry_run)
print(f'  FoldX interaction energy {args.chains[0]}-{args.chains[1]}: {ie_wt} kcal/mol')

rows = []
if args.ala_csv:
    with open(args.ala_csv) as fh:
        for r in csv.DictReader(fh):
            spec = f"{r['chain']}:{r['resname']}{r['resnum']}ALA"
            print('== Ala scan', r['label'])
            ddg, ie_m, ie_w = mutation_ddg(foldx, repaired, r['label'], [foldx_token(spec)],
                                           args.chains, args.out, args.dry_run)
            rows.append({'label': r['label'], 'type': 'Ala', 'ddG_bind_foldx': ddg,
                         'IE_mutant': ie_m, 'IE_wildtype': ie_w})
for var in args.variants:
    print('== Variant', var)
    ddg, ie_m, ie_w = mutation_ddg(foldx, repaired, var, [foldx_token(v) for v in var.split(',')],
                                   args.chains, args.out, args.dry_run)
    rows.append({'label': var, 'type': 'variant', 'ddG_bind_foldx': ddg,
                 'IE_mutant': ie_m, 'IE_wildtype': ie_w})

if rows:
    path = os.path.join(args.out, 'foldx_results.csv')
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print('Results saved to', path)
