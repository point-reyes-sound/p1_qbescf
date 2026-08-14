import numpy as np
import scipy.linalg
from pyscf import gto, scf, fci, cc
import sys
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

try:
    from src.pslb_solver import PhaseSpaceLBSolver
except ImportError:
    print("Error: src/pslb_solver.py not found.")
    sys.exit(1)

BASIS = '6-31g'
R_Y_POINTS = np.linspace(0.6, 1.4, 41) 
R_X_FIXED = 1.0
T_ELEC_FINITE = 0.06  # Ha (Updated to match H2/H3 benchmarks)

def get_h4_geometry(r_x, r_y):
    x = r_x / 2.0
    y = r_y / 2.0
    return f"H {-x} {-y} 0; H {-x} {y} 0; H {x} {y} 0; H {x} {-y} 0"

def run_h4_scan_631g_unified():
    print("=========================================================================================================")
    print(f"H4 RECTANGULAR SCAN ({BASIS}) - RHF TRAP WITH EXACT SPATIAL ENTROPY")
    print(f"Parameters: QBE T=0 (\u03C9=0.5), QBE Finite T={T_ELEC_FINITE} (\u03C9=0.5)")
    print("=========================================================================================================")
    
    results = {
        'Ry': R_Y_POINTS, 'E_RHF': [], 'E_UHF': [], 'E_FCI': [], 'E_CCSD': [],
        'E_QBE_T0': [], 'S_config_T0': [], 'S_vN_T0': [], 
        'E_QBE_T06': [], 'F_QBE_T06': [], 'S_config_T06': [], 'S_vN_T06': []
    }

    print(f"{'Ry':<5} | {'E_RHF':<9} | {'E_FCI':<9} | {'E_QBE(0)':<9} | {'S_cfg(0)':<8} | {'F_QBE(T)':<9} | {'S_cfg(T)':<8} | {'S_vN(T)':<8}")
    print("-" * 105)

    for r_y in R_Y_POINTS:
        mol = gto.M(atom=get_h4_geometry(R_X_FIXED, r_y), basis=BASIS, spin=0, symmetry=False, verbose=0)
        mol.build()

        # Mean-Field and Correlated Baselines
        mf_r = scf.RHF(mol).run(verbose=0)
        
        mf_u = scf.UHF(mol)
        dm_guess_uhf = mf_u.get_init_guess()
        dm_guess_uhf[0][0] += 0.5 
        mf_u.kernel(dm0=dm_guess_uhf, verbose=0)

        try:
            mycc = cc.CCSD(mf_r).run(verbose=0)
            e_ccsd = mycc.e_tot
        except Exception:
            e_ccsd = np.nan

        cisolver = fci.FCI(mf_r)
        e_fci_out, _ = cisolver.kernel(verbose=0)
        e_fci = e_fci_out[0] if isinstance(e_fci_out, (list, np.ndarray)) else e_fci_out

        # --- QBE Initialization ---
        # We explicitly feed the unbroken RHF state to demonstrate the topological trap
        dm_guess = mf_r.make_rdm1()

        # --- QBE T=0 ---
        solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm_t0_out = solver_t0.kernel(dm0=dm_guess, omega=0.5, tol=1e-7, verbose=False)
        dm_t0 = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
        
        # New API Call
        obs_t0 = solver_t0.compute_observables(dm_t0)
        e_qbe_t0 = obs_t0['E']
        s_config_t0 = obs_t0['S_config']
        s_vn_t0 = obs_t0['S_vN']

        # --- QBE Finite T ---
        solver_finite = PhaseSpaceLBSolver(mol, t_elec=T_ELEC_FINITE)
        dm_finite_out = solver_finite.kernel(dm0=dm_guess, omega=0.5, tol=1e-7, verbose=False)
        dm_finite = dm_finite_out[0] if isinstance(dm_finite_out, tuple) else dm_finite_out
        
        # New API Call
        obs_finite = solver_finite.compute_observables(dm_finite)
        e_qbe_finite = obs_finite['E']
        s_config_finite = obs_finite['S_config']
        s_vn_finite = obs_finite['S_vN']
        
        # Free Energy: E - T*S_vN (S_vN is correctly in nats from the solver)
        f_qbe_finite = e_qbe_finite - (T_ELEC_FINITE * s_vn_finite) 
            
        # Store Data
        results['E_RHF'].append(mf_r.e_tot)
        results['E_UHF'].append(mf_u.e_tot)
        results['E_CCSD'].append(e_ccsd)
        results['E_FCI'].append(e_fci)
        results['E_QBE_T0'].append(e_qbe_t0)
        results['S_config_T0'].append(s_config_t0)
        results['S_vN_T0'].append(s_vn_t0)
        results['E_QBE_T06'].append(e_qbe_finite)
        results['F_QBE_T06'].append(f_qbe_finite)
        results['S_config_T06'].append(s_config_finite)
        results['S_vN_T06'].append(s_vn_finite)
        
        print(f"{r_y:<5.2f} | {mf_r.e_tot:<9.5f} | {e_fci:<9.5f} | {e_qbe_t0:<9.5f} | {s_config_t0:<8.4f} | {f_qbe_finite:<9.5f} | {s_config_finite:<8.4f} | {s_vn_finite:<8.4f}")

    save_path = os.path.join(project_root, 'data', 'h4_square_scan_631g_final.npz')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_dict = {k: np.array(v) for k, v in results.items()}
    np.savez(save_path, **save_dict)
    print(f"\n>> Data safely saved to {save_path}")

if __name__ == "__main__":
    run_h4_scan_631g_unified()