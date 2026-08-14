import numpy as np
import sys
import os
import warnings
import scipy.linalg
from pyscf import gto, scf, fci, cc, mp

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)
sys.path.append(repo_root)

try:
    from src.pslb_solver import PhaseSpaceLBSolver
except ImportError:
    print("Error: src/pslb_solver.py not found.")
    sys.exit(1)

def save_checkpoint(path, data_dict):
    save_dict = {k: np.array(v) for k, v in data_dict.items()}
    np.savez(path, **save_dict)

def get_d3h_geometry(r_ang):
    y_top = r_ang / np.sqrt(3)
    x_bot = r_ang / 2.0
    y_bot = r_ang / (2.0 * np.sqrt(3))
    return f"H 0.0 {y_top:.8f} 0.0; H {-x_bot:.8f} {-y_bot:.8f} 0.0; H {x_bot:.8f} {-y_bot:.8f} 0.0"

def run_sym_dissoc():
    print("=========================================================================================================")
    print("MASTER BENCHMARK: H3 Symmetric Dissociation (cc-pVDZ)")
    print("Range: 0.4 - 6.0 A | Points: 141 | Initialization: Adiabatic State Continuation")
    print("Parameters: T=0 (\u03C9=0.5), T=0.06 (\u03C9=0.5)")
    print("=========================================================================================================")
    
    r_vals = np.linspace(0.4, 6.0, 141)
    
    results = {
        'R': [], 'E_FCI': [], 'E_ROHF': [], 'E_UHF': [], 'E_MP2': [], 'E_CCSD': [],
        'E_FT_UHF': [], 'F_FT_UHF': [], 'E_QBE_T0': [], 'S_QBE_T0': [], 'S_vN_T0': [], 
        'E_QBE_T06': [], 'F_QBE_T06': [], 'S_QBE_T06': [], 'S_vN_T06': [], 
        'Gap_ROHF': [], 'Gap_QBE_T0': [], 'Gap_QBE_T06': [], 'Hessian_Eig': []
    }
    
    save_path = os.path.join(repo_root, 'data', 'raw', 'fig3_h3_dissociation.npz')
    
    print(f"{'R':<4} | {'E_FCI':<9} | {'E_ROHF':<9} | {'E_UHF':<9} | {'E_QBE(0)':<9} | {'S_cnf(0)':<8} | {'F_QBE(.06)':<10} | {'S_vN(.06)':<10} | {'λ0(Hess)':<9}")
    print("-" * 105)

    dm_prev_rohf = None

    for i, r in enumerate(r_vals):
        mol = gto.M(
            atom=get_d3h_geometry(r),
            basis='cc-pvdz', 
            charge=0, spin=1, verbose=0, symmetry=True
        )
        
        hcore = scf.hf.get_hcore(mol)
        
        # 1. ROHF
        mf = scf.ROHF(mol)
        if dm_prev_rohf is None:
            mf.kernel(verbose=0) 
        else:
            mf.kernel(dm0=dm_prev_rohf, verbose=0) 
            
        e_rohf = mf.e_tot
        dm_rohf = mf.make_rdm1()
        dm_prev_rohf = dm_rohf 
        gap_rohf = mf.mo_energy[1] - mf.mo_energy[0]
        
        # 2. Hessian
        mo_occ_a = np.zeros_like(mf.mo_occ)
        mo_occ_b = np.zeros_like(mf.mo_occ)
        mo_occ_a[mf.mo_occ > 0] = 1.0
        mo_occ_b[mf.mo_occ == 2] = 1.0
        
        mf_u_hess = scf.UHF(mol)
        mf_u_hess.mo_coeff = np.array([mf.mo_coeff, mf.mo_coeff])
        mf_u_hess.mo_occ = np.array([mo_occ_a, mo_occ_b])
        mf_u_hess.mo_energy = np.array([mf.mo_energy, mf.mo_energy]) 
        
        mf_newton = scf.newton(mf_u_hess)
        g, hop, hdiag = mf_newton.gen_g_hop(mf_u_hess.mo_coeff, mf_u_hess.mo_occ)
        size = len(hdiag)
        hessian_matrix = np.zeros((size, size))
        for j in range(size):
            vec = np.zeros(size)
            vec[j] = 1.0
            hessian_matrix[:, j] = hop(vec)
            
        lowest_eig = np.min(np.linalg.eigvalsh(hessian_matrix))
        
        # 3. UHF
        mf_u = scf.UHF(mol)
        dm_init = mf_u.get_init_guess(key='minao')
        dm_init[0][0, 0] += 0.5 
        mf_u.kernel(dm0=dm_init, verbose=0)
        e_uhf = mf_u.e_tot
        dm_uhf = mf_u.make_rdm1()
        dm_uhf_total = dm_uhf[0] + dm_uhf[1] 

        # 4. FT-UHF 
        mf_ft = scf.UHF(mol)
        mf_ft = scf.addons.smearing_(mf_ft, sigma=0.06, method='fermi')
        mf_ft.kernel(dm0=dm_init, verbose=0) 
        e_ftuhf = mf_ft.energy_elec()[0] + mol.energy_nuc()
        f_ftuhf = mf_ft.e_tot 

        # 5. MP2 / CCSD
        try:
            mymp = mp.MP2(mf).run(verbose=0)
            e_mp2 = mymp.e_tot
        except Exception:
            e_mp2 = np.nan
        try:
            mycc = cc.CCSD(mf).run(verbose=0)
            e_ccsd = mycc.e_tot
        except Exception:
            e_ccsd = np.nan
        
        # 6. FCI
        e_fci = fci.FCI(mol, mf.mo_coeff).kernel(verbose=0)[0]
        mf_u_dummy = scf.UHF(mol)
        
        # =========================================================
        # 7. QBE Limit (T=0, Omega=0.5)
        # =========================================================
        dm_guess_t0 = (1.0 - 1e-3) * dm_rohf + 1e-3 * dm_uhf_total
            
        solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm_t0_out = solver_t0.kernel(dm0=dm_guess_t0, omega=0.5, tol=1e-7, verbose=False)
        dm_t0 = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
        
        v_eff_t0 = mf_u_dummy.get_veff(mol, dm_t0)
        if dm_t0.ndim == 3:
            h_part_t0 = np.einsum('ij,ji->', hcore, dm_t0[0] + dm_t0[1]).real
            v_part_t0 = 0.5 * (np.einsum('ij,ji->', v_eff_t0[0], dm_t0[0]).real + 
                               np.einsum('ij,ji->', v_eff_t0[1], dm_t0[1]).real)
        else:
            v_eff_t0_2d = v_eff_t0[0] if v_eff_t0.ndim == 3 else v_eff_t0
            h_part_t0 = np.einsum('ij,ji->', hcore, dm_t0).real
            v_part_t0 = 0.5 * np.einsum('ij,ji->', v_eff_t0_2d, dm_t0).real
            
        e_qbe_t0 = h_part_t0 + v_part_t0 + mol.energy_nuc()
        
        # Rely on the rigorous class method for entropies
        obs_t0 = solver_t0.compute_observables(dm_t0)
        s_config_t0 = obs_t0['S_config']
        s_vn_t0_bits = obs_t0['S_vN'] / np.log(2.0)
        
        # =========================================================
        # 8. QBE Hydrodynamic (T=0.06, Omega=0.5)
        # =========================================================
        dm_guess_t06 = (1.0 - 1e-3) * dm_rohf + 1e-3 * dm_uhf_total
            
        solver_hyd = PhaseSpaceLBSolver(mol, t_elec=0.06)
        dm_hyd_out = solver_hyd.kernel(dm0=dm_guess_t06, omega=0.5, tol=1e-7, verbose=False)
        dm_hyd = dm_hyd_out[0] if isinstance(dm_hyd_out, tuple) else dm_hyd_out
        
        v_eff_hyd = mf_u_dummy.get_veff(mol, dm_hyd)
        if dm_hyd.ndim == 3:
            h_part_hyd = np.einsum('ij,ji->', hcore, dm_hyd[0] + dm_hyd[1]).real
            v_part_hyd = 0.5 * (np.einsum('ij,ji->', v_eff_hyd[0], dm_hyd[0]).real + 
                                np.einsum('ij,ji->', v_eff_hyd[1], dm_hyd[1]).real)
        else:
            v_eff_hyd_2d = v_eff_hyd[0] if v_eff_hyd.ndim == 3 else v_eff_hyd
            h_part_hyd = np.einsum('ij,ji->', hcore, dm_hyd).real
            v_part_hyd = 0.5 * np.einsum('ij,ji->', v_eff_hyd_2d, dm_hyd).real
            
        e_qbe_t06 = h_part_hyd + v_part_hyd + mol.energy_nuc()
        
        # Rely on the rigorous class method for entropies
        obs_t06 = solver_hyd.compute_observables(dm_hyd)
        s_config_t06 = obs_t06['S_config']
        s_vn_t06_nats = obs_t06['S_vN']
        s_vn_t06_bits = s_vn_t06_nats / np.log(2.0)
        
        # Exact Free Energy Evaluation using Nats
        f_qbe_t06 = e_qbe_t06 - (0.06 * s_vn_t06_nats)
        
        # Store
        results['R'].append(r)
        results['E_FCI'].append(e_fci)
        results['E_ROHF'].append(e_rohf)
        results['E_UHF'].append(e_uhf)
        results['E_MP2'].append(e_mp2)
        results['E_CCSD'].append(e_ccsd)
        results['E_FT_UHF'].append(e_ftuhf)
        results['F_FT_UHF'].append(f_ftuhf)
        results['E_QBE_T0'].append(e_qbe_t0)
        results['S_QBE_T0'].append(s_config_t0)
        results['S_vN_T0'].append(s_vn_t0_bits)
        results['E_QBE_T06'].append(e_qbe_t06) 
        results['F_QBE_T06'].append(f_qbe_t06)
        results['S_QBE_T06'].append(s_config_t06)
        results['S_vN_T06'].append(s_vn_t06_bits)
        results['Hessian_Eig'].append(lowest_eig)
        
        print(f"{r:<4.2f} | {e_fci:<9.5f} | {e_rohf:<9.5f} | {e_uhf:<9.5f} | {e_qbe_t0:<9.5f} | {s_config_t0:<8.4f} | {f_qbe_t06:<10.5f} | {s_vn_t06_bits:<10.4f} | {lowest_eig:<9.5f}")

        if (i % 5 == 0) or (i == len(r_vals) - 1):
            save_checkpoint(save_path, results)

    print(f"\n>> Full Benchmark saved to {save_path}")

if __name__ == "__main__":
    run_sym_dissoc()