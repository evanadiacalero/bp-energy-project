# =====================================================================
# interface_images.pml  -  Step 4: PyMOL images of the A-B interface (2vgb)
#
# Run in PyMOL:  File > Run Script...  and choose this file
#           (or type   @interface_images.pml   in the PyMOL command line)
#
# Needs, in this folder:
#   2vgb_fixed.pdb                      (the structure)
#   results_7A/interface_AB/*_top_interactions.csv  (from analysis.py, read via ../bp-energy-project/)
#   results_7A/interface_AB/*_residue_energies.csv  (from analysis.py)
# Without the CSVs it still runs, but key residues / energy colours are empty.
#
# NOTE: in .pml files a comment must be on its own line (no "# ..." after a command)
# =====================================================================

reinitialize
cd ~/Documents/BioPhysics/Energy_analysis_project/2vgb

# ---------------------------------------------------------------------
# 1. Load the structure, keep only the dimer A-B
# ---------------------------------------------------------------------
load 2vgb_fixed.pdb, cplx
remove not (chain A+B)
remove solvent or inorganic

# ---------------------------------------------------------------------
# 2. General appearance
# ---------------------------------------------------------------------
bg_color white
set ray_opaque_background, 1
set antialias, 2
set ray_shadows, 0
set depth_cue, 0
set cartoon_transparency, 0.5
set stick_radius, 0.25
set dash_gap, 0.2
set dash_radius, 0.07
set label_size, 20
set label_color, black
set float_labels, 1

# ---------------------------------------------------------------------
# 3. Interface residues = same definition as Step 1 and the script:
#    any atom closer than the cut-off (7 A) to any atom of the other chain.
#    If you used another cut-off, change the 7 in the two lines below.
# ---------------------------------------------------------------------
select ifA, byres (chain A within 7 of chain B)
select ifB, byres (chain B within 7 of chain A)
select iface, ifA or ifB

# ---------------------------------------------------------------------
# 4. Read the results of analysis_interface.py
#    - key_res: residues of the table of main interactions (top pairs)
#    - B-factor column <- per-residue interaction energy (kcal/mol)
# ---------------------------------------------------------------------
python
import csv, glob, re
import numpy as np
from pymol import cmd

def sel_of(label):
    """'ARG123A' -> '(chain A and resi 123)'"""
    m = re.match(r'^([A-Z]{3})(-?\d+)([A-Z])$', label.strip())
    return f'(chain {m.group(3)} and resi {m.group(2)})' if m else None

keys = set()
top = glob.glob('../bp-energy-project/results_7A/interface_AB/*_top_interactions.csv') or glob.glob('*_top_interactions.csv')
if top:
    with open(top[0]) as fh:
        for row in csv.DictReader(fh):
            for col in ('res_A', 'res_B'):
                s = sel_of(row[col])
                if s:
                    keys.add(s)
    print(f'key_res: {len(keys)} residues read from {top[0]}')
else:
    print('WARNING: no *_top_interactions.csv here - run analysis_interface.py first')
cmd.select('key_res', ' or '.join(sorted(keys)) if keys else 'none')

cmd.alter('all', 'b = 0.0')
res = glob.glob('../bp-energy-project/results_7A/interface_AB/*_residue_energies.csv') or glob.glob('*_residue_energies.csv')
if res:
    with open(res[0]) as fh:
        for row in csv.DictReader(fh):
            s = sel_of(row['residue'])
            if s:
                cmd.alter(s, f"b = {float(row['E_residue'])}")
    print(f'Residue energies put in the B-factor column from {res[0]}')
else:
    print('WARNING: no *_residue_energies.csv here - energy colours will be white')

def look_from(partner, target):
    """Camera looking at the interface of 'target' from the side of 'partner'
       (the 'open book' view: partner hidden, its footprint on target visible)"""
    patch = f'({target}) and byres (({target}) within 7 of ({partner}))'
    ct = np.array(cmd.centerofmass(target))
    cp = np.array(cmd.centerofmass(partner))
    cmd.orient(patch)
    for axis in ('y', 'x'):
        R = np.array(cmd.get_view()[:9]).reshape(3, 3)
        d = (cp - ct) @ R
        d /= np.linalg.norm(d)
        if axis == 'y':
            cmd.turn('y', np.degrees(np.arctan2(d[0], d[2])))
        else:
            cmd.turn('x', -np.degrees(np.arctan2(d[1], d[2])))
    cmd.zoom(patch, 8)
    cmd.clip('slab', 250, patch)
cmd.extend('look_from', look_from)
python end

select keyA, key_res and chain A
select keyB, key_res and chain B

# ---------------------------------------------------------------------
# 5. Interactions between the key residues (dashed lines)
#    criteria similar to those of analysis_interface.py
# ---------------------------------------------------------------------
# 5a. hydrogen bonds (PyMOL polar contacts)
distance hbonds, keyA, keyB, mode=2
color yellow, hbonds

# 5b. salt bridges: N+ of Arg/Lys <-> O- of Asp/Glu, <= 4.0 A
select posA, keyA and ((resn ARG and name NE+NH1+NH2) or (resn LYS and name NZ))
select negA, keyA and ((resn ASP and name OD1+OD2) or (resn GLU and name OE1+OE2))
select posB, keyB and ((resn ARG and name NE+NH1+NH2) or (resn LYS and name NZ))
select negB, keyB and ((resn ASP and name OD1+OD2) or (resn GLU and name OE1+OE2))
distance salt_bridges, posA, negB, 4.0
distance salt_bridges, posB, negA, 4.0
color magenta, salt_bridges

# 5c. hydrophobic contacts: side-chain C of apolar residues, <= 4.5 A
select hphA, keyA and resn ALA+VAL+LEU+ILE+MET+PHE+TRP+PRO and elem C and not name C+CA
select hphB, keyB and resn ALA+VAL+LEU+ILE+MET+PHE+TRP+PRO and elem C and not name C+CA
distance hydrophobic, hphA, hphB, 4.5
color grey50, hydrophobic

hide labels, hbonds
hide labels, salt_bridges
hide labels, hydrophobic
deselect

# =====================================================================
# IMAGES   (ray = high quality render, png = save to file)
# You can always rotate/zoom by hand afterwards and re-type the
# "ray" + "png" lines to save the view you like.
# =====================================================================

# ---- Image 1: overview of the dimer, interface coloured --------------
hide everything
disable hbonds salt_bridges hydrophobic
show surface
color palecyan, chain A
color lightpink, chain B
color tv_blue, ifA
color raspberry, ifB
orient
turn x, -60
ray 2400, 1800
png 01_overview_interface.png, dpi=300

# ---- Images 2 and 3: "open book" views, coloured by residue energy --
#      each chain as its own object, so its surface is computed alone
#      (otherwise the buried interface would appear as a hole)
#      blue = favourable (E < 0), white = ~0, red = unfavourable (E > 0)
create A_only, cplx and chain A
create B_only, cplx and chain B
select ifA_only, byres (A_only within 7 of (cplx and chain B))
select ifB_only, byres (B_only within 7 of (cplx and chain A))
disable cplx

hide everything
disable B_only
show surface, A_only
color grey80, A_only
spectrum b, blue_white_red, ifA_only, minimum=-5, maximum=5
look_from cplx and chain B, cplx and chain A
enable cplx
hide everything, cplx
ray 2400, 1800
png 02_openbook_A_energy.png, dpi=300

hide everything
hide labels
disable A_only
enable B_only
show surface, B_only
color grey80, B_only
spectrum b, blue_white_red, ifB_only, minimum=-5, maximum=5
look_from cplx and chain A, cplx and chain B
ray 2400, 1800
png 03_openbook_B_energy.png, dpi=300
disable B_only

# ---- Image 4: close-up of the key residue pairs and their interactions
hide everything
hide labels
enable cplx
show cartoon
color palecyan, chain A
color lightpink, chain B
show sticks, key_res and not name C+O+N
color tv_blue, keyA and elem C
color raspberry, keyB and elem C
util.cnc key_res
enable hbonds salt_bridges hydrophobic
label key_res and name CA, "%s%s%s" % (resn, resi, chain)
orient key_res
ray 2400, 1800
png 04_key_interactions.png, dpi=300

# keep everything as a PyMOL session to explore later (File > Open)
save 2vgb_interface.pse
