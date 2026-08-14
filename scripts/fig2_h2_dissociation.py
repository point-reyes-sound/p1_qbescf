import numpy as np
import sys
import os
import warnings
from pyscf import gto, scf, fci, cc

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)
sys.path.append(repo_root)

# Updated naming and path convention consistent with fig1_convergence.py
data_save_path = os.path.join(repo_root, 'data', 'raw', 'fig2_h2_dissociation.npz')

try:
    from src.pslb_solver import PhaseSpaceLBSolver
    HAS_QBE = True
except ImportError:
    print("Error: src/pslb_solver.py not found.")
    HAS_QBE = False

def run_h2_dissociation_test():
    print("="*155)
    print(" HIGH-T BENCHMARK: H2 Dissociation (cc-pVTZ) with Raw Kinetic Symmetry Breaking")
    print(f" Data Save Path: {data_save_path}")
    print("="*155)
    
    R_grid = np.concatenate([
        np.linspace(0.4, 0.9, 11),   
        np.linspace(1.0, 1.5, 26),   
        np.linspace(1.6, 4.0, 25)    
    ])
    r_vals = np.sort(np.unique(R_grid))
    
    results = {
        'R': [], 'E_FCI': [], 'E_RHF': [], 'E_CCSD': [], 'E_UHF_Perturbed': [],
        'E_QBE_T0': [], 'S_Conf_T0': [], 'S_vN_T0': [],
        'E_QBE_T06': [], 'F_QBE_T06': [], 'S_Conf_T06': [], 'S_vN_T06': []
    }
    
    header = (
        f"{'R (A)':<6} | {'E_FCI':<9} | {'E_RHF':<9} | {'E_CCSD':<9} | {'E_UHF_brk':<9} | "
        f"{'E_QBE(T=0)':<10} | {'S_cfg(T=0)':<10} | {'S_vN(T=0)':<9} | "
        f"{'E_QBE(.06)':<10} | {'F_QBE(.06)':<10} | {'S_vN(.06)':<10}"
    )
    print(header)
    print("-" * len(header))

    for r in r_vals:
        mol = gto.M(atom=f"H 0.0 0.0 0.0; H 0.0 0.0 {r:.6f}", basis='cc-pvtz', charge=0, spin=0, verbose=0, symmetry=False)
        
        # --- Standard Benchmarks ---
        mf_rhf = scf.RHF(mol).run(verbose=0)
        e_rhf = mf_rhf.e_tot
        e_fci = fci.FCI(mol, mf_rhf.mo_coeff).kernel(verbose=0)[0]
        
        try:
            mycc = cc.CCSD(mf_rhf).run(verbose=0)
            e_ccsd = mycc.e_tot
        except Exception:
            e_ccsd = np.nan
        
        mf_uhf_pert = scf.UHF(mol)
        dm_init = mf_uhf_pert.get_init_guess(key='minao')
        dm_init[0][0, 0] += 0.5  
        dm_init[1][0, 0] -= 0.5  
        mf_uhf_pert.kernel(dm0=dm_init, verbose=0)
        e_uhf_pert = mf_uhf_pert.e_tot
        
        if HAS_QBE:
            # --- RAW KINETIC GUESS GENERATION ---
            # Completely bypassing the converged PySCF UHF density
            dm_sym = scf.hf.get_init_guess(mol, key='minao')
            dm_guess_raw = np.array([dm_sym / 2.0, dm_sym / 2.0])
            
            aoslices = mol.aoslice_by_atom()
            p0_start = aoslices[0][2]
            p1_start = aoslices[1][2]
            
            delta = 0.5
            dm_guess_raw[0, p0_start, p0_start] += delta
            dm_guess_raw[0, p1_start, p1_start] -= delta
            dm_guess_raw[1, p0_start, p0_start] -= delta
            dm_guess_raw[1, p1_start, p1_start] += delta
            
            # --- T = 0 QBE Relaxation ---
            solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
            dm_t0_out = solver_t0.kernel(dm0=dm_guess_raw, omega=0.5, tol=1e-7, verbose=False)
            dm_t0 = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
            
            obs_t0 = solver_t0.compute_observables(dm_t0)
            s_conf_t0 = obs_t0['S_config']
            s_vn_t0_bits = obs_t0['S_vN'] / np.log(2.0)
            
            dummy_uhf = scf.UHF(mol)
            hcore = dummy_uhf.get_hcore()
            veff_t0 = dummy_uhf.get_veff(mol, dm_t0)
            e_qbe_t0 = dummy_uhf.energy_elec(dm_t0, hcore, veff_t0)[0] + mol.energy_nuc()
            
            # --- T = 0.06 QBE Relaxation ---
            solver_t06 = PhaseSpaceLBSolver(mol, t_elec=0.06)
            dm_t06_out = solver_t06.kernel(dm0=dm_guess_raw, omega=0.5, tol=1e-7, verbose=False)
            dm_t06 = dm_t06_out[0] if isinstance(dm_t06_out, tuple) else dm_t06_out
            
            obs_t06 = solver_t06.compute_observables(dm_t06)
            s_conf_t06 = obs_t06['S_config']
            s_vn_t06_nats = obs_t06['S_vN']
            s_vn_t06_bits = s_vn_t06_nats / np.log(2.0)

            veff_t06 = dummy_uhf.get_veff(mol, dm_t06)
            e_qbe_t06 = dummy_uhf.energy_elec(dm_t06, hcore, veff_t06)[0] + mol.energy_nuc()
            f_qbe_t06 = e_qbe_t06 - (0.06 * s_vn_t06_nats)
            
            results['E_QBE_T0'].append(e_qbe_t0)
            results['S_Conf_T0'].append(s_conf_t0)
            results['S_vN_T0'].append(s_vn_t0_bits)
            
            results['E_QBE_T06'].append(e_qbe_t06)
            results['F_QBE_T06'].append(f_qbe_t06)
            results['S_Conf_T06'].append(s_conf_t06)
            results['S_vN_T06'].append(s_vn_t06_bits)
        
        results['R'].append(r)
        results['E_FCI'].append(e_fci)
        results['E_RHF'].append(e_rhf)
        results['E_CCSD'].append(e_ccsd)
        results['E_UHF_Perturbed'].append(e_uhf_pert)
        
        if HAS_QBE:
            print(f"{r:<6.2f} | {e_fci:<9.5f} | {e_rhf:<9.5f} | {e_ccsd:<9.5f} | {e_uhf_pert:<9.5f} | "
                  f"{e_qbe_t0:<10.5f} | {s_conf_t0:<10.5f} | {s_vn_t0_bits:<9.5f} | "
                  f"{e_qbe_t06:<10.5f} | {f_qbe_t06:<10.5f} | {s_vn_t06_bits:<10.5f}")

    os.makedirs(os.path.dirname(data_save_path), exist_ok=True)
    np.savez(data_save_path, **{k: np.array(v) for k, v in results.items()})
    print(f"\n>> Data safely saved to {data_save_path}")

if __name__ == "__main__":
    run_h2_dissociation_test()