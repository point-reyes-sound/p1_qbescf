import numpy as np
from pyscf import gto, scf
import sys
import os
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

def build_raw_kinetic_guess(mol, kick=0.5):
    """Constructs the raw kinetic guess mimicking isolated atoms for T=0 advection."""
    dm_sym = scf.hf.get_init_guess(mol, key='minao')
    dm_guess_raw = np.array([dm_sym / 2.0, dm_sym / 2.0])
    
    aoslices = mol.aoslice_by_atom()
    p0_start = aoslices[0][2]
    p1_start = aoslices[1][2]
    
    dm_guess_raw[0, p0_start, p0_start] += kick
    dm_guess_raw[0, p1_start, p1_start] -= kick
    dm_guess_raw[1, p0_start, p0_start] -= kick
    dm_guess_raw[1, p1_start, p1_start] += kick
    
    return dm_guess_raw

def explicit_uqbe_relaxation(mol, dm_init, t_elec, omega, tol=1e-7, max_cycle=5000):
    """
    Explicit solver loop tracking exact cycle counts and final convergence differentials.
    """
    mf_u = scf.UHF(mol)
    h_core = mf_u.get_hcore()
    S = mol.intor('int1e_ovlp')
    
    s_evals, s_evecs = np.linalg.eigh(S)
    s_inv_half = s_evecs @ np.diag(s_evals**(-0.5)) @ s_evecs.T
    s_half = s_evecs @ np.diag(np.sqrt(s_evals)) @ s_evecs.T
    
    dm = dm_init.copy()
    nelec = mol.nelec 
    
    cycles = 0
    diff = 1.0
    for step in range(max_cycle):
        cycles += 1
        dm_prev = dm.copy()
        v_eff = mf_u.get_veff(mol, dm)
        fock = h_core + v_eff
        
        dm_eq = np.zeros_like(dm)
        for s in [0, 1]:
            f_orth = s_inv_half.T @ fock[s] @ s_inv_half
            evals, evecs = np.linalg.eigh(f_orth)
            c = s_inv_half @ evecs
            
            if t_elec == 0.0:
                f_occ = np.zeros_like(evals)
                f_occ[:nelec[s]] = 1.0
            else:
                mu_low, mu_high = -10.0, 10.0
                for _ in range(60):
                    mu = 0.5 * (mu_low + mu_high)
                    exp_val = np.clip((evals - mu) / t_elec, -100, 100)
                    f_occ = 1.0 / (1.0 + np.exp(exp_val))
                    if np.sum(f_occ) > nelec[s]:
                        mu_high = mu
                    else:
                        mu_low = mu
                        
            dm_eq[s] = (c * f_occ) @ c.T
        
        dm = (1.0 - omega) * dm_prev + omega * dm_eq
        diff = np.linalg.norm(dm - dm_prev)
        
        if diff < tol:
            break
            
    P_spatial = dm[0] + dm[1]
    P_ortho = s_half @ P_spatial @ s_half
    occs = np.linalg.eigvalsh(P_ortho)
    p = np.clip(occs / 2.0, 1e-15, 1.0 - 1e-15)
    s_config = -np.sum(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
            
    return cycles, s_config, diff

def run_integrated_validation():
    print("=======================================================================================================")
    print("  COULSON-FISCHER VALIDATION: KINETIC ERGODICITY (T=0) vs. THERMODYNAMIC PROBE (T=0.002)")
    print("=======================================================================================================")
    
    bases = ['sto-3g', '6-31g', 'cc-pvdz', 'cc-pvtz', 'aug-cc-pvtz']
    R_grid = np.linspace(1.100, 1.250, 151) 
    
    optimal_kicks = {
        'sto-3g': 0.1,       
        '6-31g': 0.2,        
        'cc-pvdz': 0.1,      
        'cc-pvtz': 0.1,      
        'aug-cc-pvtz': 0.1   
    }
    
    summary_rows = []
    
    for basis in bases:
        print(f"\n>> Processing Basis: {basis.upper()}")
        print(f"    {'R (A)':<6} | {'Kinetic Advection (T=0)':<33} | {'Thermodynamic Probe (T=0.002)':<33}")
        print("-" * 80)
        
        e_diff_array = []
        kick = optimal_kicks[basis]
        
        s_kin_array, cycles_kin_array = [], []
        s_thm_array, cycles_thm_array = [], []
        
        for r in R_grid:
            mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', basis=basis, verbose=0, symmetry=False)
            
            mf_r = scf.RHF(mol).run(verbose=0)
            mf_u = scf.UHF(mol)
            
            dm_mix = mf_u.get_init_guess(key='mix')
            mf_u.kernel(dm0=dm_mix, verbose=0)
            
            if abs(mf_u.e_tot - mf_r.e_tot) < 1e-6:
                dm_k = mf_u.make_rdm1()
                aoslices = mol.aoslice_by_atom()
                p0_start = aoslices[0][2]
                p1_start = aoslices[1][2]
                
                dm_k[0, p0_start, p0_start] += kick
                dm_k[0, p1_start, p1_start] -= kick
                dm_k[1, p0_start, p0_start] -= kick
                dm_k[1, p1_start, p1_start] += kick
                
                mf_u.kernel(dm0=dm_k, verbose=0)
                
            e_diff = abs(mf_r.e_tot - mf_u.e_tot)
            e_diff_array.append(e_diff)
            dm_uhf = mf_u.make_rdm1()
            
            dm_guess_raw = build_raw_kinetic_guess(mol, kick=0.5)
            cyc_k, s_cfg_k, diff_k = explicit_uqbe_relaxation(
                mol, dm_guess_raw, t_elec=0.0, omega=0.5, tol=1e-7, max_cycle=5000
            )
            s_kin_array.append(s_cfg_k)
            cycles_kin_array.append(cyc_k)
            
            cyc_t, s_cfg_t, diff_t = explicit_uqbe_relaxation(
                mol, dm_uhf, t_elec=0.002, omega=0.5, tol=1e-7, max_cycle=5000
            )
            s_thm_array.append(s_cfg_t)
            cycles_thm_array.append(cyc_t)
            
            print(f"    {r:.3f}  | {cyc_k:>4} cycles (dP = {diff_k:.1e}) | S={s_cfg_k:.2f} | {cyc_t:>4} cycles (dP = {diff_t:.1e}) | S={s_cfg_t:.2f}")
            
        e_diff_array = np.array(e_diff_array)
        
        divergence_idx = np.where(e_diff_array > 1e-7)[0]
        idx_true = divergence_idx[0] if len(divergence_idx) > 0 else 0
        r_energy = R_grid[idx_true] if len(divergence_idx) > 0 else np.nan
            
        idx_kin = np.argmax(np.gradient(np.array(s_kin_array)))
        r_kin = R_grid[idx_kin]
        delta_kin = abs(r_energy - r_kin) if not np.isnan(r_energy) else np.nan
        steps_kin = cycles_kin_array[idx_kin]
        
        idx_thm = np.argmax(np.gradient(np.array(s_thm_array)))
        r_thm = R_grid[idx_thm]
        delta_thm = abs(r_energy - r_thm) if not np.isnan(r_energy) else np.nan
        steps_thm = cycles_thm_array[idx_thm]
        
        summary_rows.append(
            f"{basis.upper():<12} | {r_energy:<10.4f} | {r_kin:<10.4f} | {delta_kin:<8.4f} | {steps_kin:<8} | {r_thm:<10.4f} | {delta_thm:<8.4f} | {steps_thm:<8}"
        )

    print("\n\n" + "="*105)
    print(" "*35 + "FINAL SI TABLE SUMMARY")
    print("="*105)
    header = (
        f"{'Basis Set':<12} | {'R_True (A)':<10} | "
        f"{'R_Kin (A)':<10} | {'|D_Kin|':<8} | {'Step_Kin':<8} | "
        f"{'R_Thm (A)':<10} | {'|D_Thm|':<8} | {'Step_Thm':<8}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(row)
    print("="*105 + "\n")

if __name__ == "__main__":
    run_integrated_validation()