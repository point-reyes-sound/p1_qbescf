import numpy as np
import sys
import os
import warnings
import scipy.linalg
from pyscf import gto, scf
from pyscf.tools import cubegen

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)
cube_dir = os.path.join(repo_root, 'data', 'cubes')
os.makedirs(cube_dir, exist_ok=True)
sys.path.append(repo_root)

try:
    from src.pslb_solver import PhaseSpaceLBSolver
except ImportError:
    print("Error: src/pslb_solver.py not found.")
    sys.exit(1)

def get_d3h_geometry(r_ang):
    y_top = r_ang / np.sqrt(3)
    x_bot = r_ang / 2.0
    y_bot = r_ang / (2.0 * np.sqrt(3))
    return f"H 0.0 {y_top:.8f} 0.0; H {-x_bot:.8f} {-y_bot:.8f} 0.0; H {x_bot:.8f} {-y_bot:.8f} 0.0"

def generate_orbital_cubes():
    print("=====================================================================")
    print("GENERATING SYMMETRY-LOCKED NATURAL ORBITAL ISOSURFACES")
    print("=====================================================================")
    
    critical_geometries = [0.68, 1.52, 3.60]
    dm_prev_rohf = None

    for r in critical_geometries:
        print(f"\n>> Processing R = {r:.2f} A...")
        mol = gto.M(atom=get_d3h_geometry(r), basis='cc-pvdz', charge=0, spin=1, verbose=0, symmetry=True)
        S_ovlp = mol.intor('int1e_ovlp')
        
        mf = scf.ROHF(mol)
        if dm_prev_rohf is None:
            mf.kernel(verbose=0) 
        else:
            mf.kernel(dm0=dm_prev_rohf, verbose=0) 
        dm_rohf = mf.make_rdm1()
        dm_prev_rohf = dm_rohf 
        
        mf_u = scf.UHF(mol)
        dm_init = mf_u.get_init_guess(key='minao')
        dm_init[0][0, 0] += 0.5 
        mf_u.kernel(dm0=dm_init, verbose=0)
        dm_uhf_total = mf_u.make_rdm1()[0] + mf_u.make_rdm1()[1]
        
        dm_guess_t0 = (1.0 - 1e-3) * dm_rohf + 1e-3 * dm_uhf_total
        solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm_t0_out = solver_t0.kernel(dm0=dm_guess_t0, omega=0.5, tol=1e-7, verbose=False)
        
        dm_fluid = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
        dm_spatial = dm_fluid[0] + dm_fluid[1] if dm_fluid.ndim == 3 else dm_fluid

        s_evals, s_evecs = scipy.linalg.eigh(S_ovlp)
        S_half = s_evecs @ np.diag(np.sqrt(s_evals)) @ s_evecs.T
        S_inv_half = s_evecs @ np.diag(1.0 / np.sqrt(s_evals)) @ s_evecs.T
        
        P_ortho = S_half @ dm_spatial @ S_half
        no_occs, evecs_ortho = scipy.linalg.eigh(P_ortho)
        
        # Get top 3 orbitals
        idx = np.argsort(no_occs)[::-1][:3]
        top_coeffs = S_inv_half @ evecs_ortho[:, idx]
        
        # --- SYMMETRY LOCKING ---
        c1_top = abs(top_coeffs[0, 1])
        c2_top = abs(top_coeffs[0, 2])
        
        if c1_top < c2_top:
            idx_horizontal = 1
            idx_vertical = 2
        else:
            idx_horizontal = 2
            idx_vertical = 1
            
        locked_indices = [0, idx_horizontal, idx_vertical]
        
        for col, orig_idx in enumerate(locked_indices):
            coeff = top_coeffs[:, orig_idx]
            
            # Fetch the exact spatial occupation for this orbital
            p_val = no_occs[idx[orig_idx]]
            
            # --- PHASE LOCKING ---
            max_c_idx = np.argmax(np.abs(coeff))
            if coeff[max_c_idx] < 0:
                coeff = -coeff
                
            # Embed the occupation value into the filename
            filename = os.path.join(cube_dir, f'h3_p{col+1}_R{r:.2f}_occ{p_val:.4f}.cube')
            cubegen.orbital(mol, filename, coeff, nx=80, ny=80, nz=80)
            print(f"   Saved: h3_p{col+1}_R{r:.2f}_occ{p_val:.4f}.cube")

if __name__ == "__main__":
    generate_orbital_cubes()