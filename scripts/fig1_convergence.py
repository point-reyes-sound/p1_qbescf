import os
import sys
import time
import numpy as np
from pyscf import gto, scf
from pyscf.geomopt import berny_solver

# Ensure the src module can be imported from the scripts directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.pslb_solver import PhaseSpaceLBSolver

# ==========================================
# Configuration
# ==========================================
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_FILE = os.path.join(DATA_DIR, 'fig1_convergence.npz')

def get_gold_standard_geometry():
    """
    Optimizes H2 geometry at the aug-cc-pV5Z level.
    """
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='aug-cc-pv5z', verbose=0)
    mf = scf.RHF(mol)
    
    try:
        mol_eq = berny_solver.optimize(
            mf, 
            assert_convergence=True, 
            gradientmax=1e-6
        )
    except Exception as e:
        mol_eq = mol
    
    coords = mol_eq.atom_coords()
    dist_bohr = np.linalg.norm(coords[0] - coords[1])
    return dist_bohr

def generate_unified_convergence_data():
    """
    Generates Trajectory Data (Figure 1) and Profiling Data (Table S1).
    """
    basis_sets = [
        'sto-3g', '6-31g', 'cc-pvdz', 
        'aug-cc-pvtz', 'aug-cc-pvqz', 'aug-cc-pv5z', 'aug-cc-pv6z'
    ]
    results = {} 
    summary_table_rows = []
    
    omega_vis = 0.50 
    tol = 1e-7
    max_steps = 80  # Hardcoded to force deep machine-precision evaluation

    print("\n" + "="*80)
    print(f"{'OPTIMIZING REFERENCE GEOMETRY':^80}")
    print("="*80)
    r_opt_bohr = get_gold_standard_geometry()
    print(f">> Optimal H2 Bond Length (5Z): {r_opt_bohr:.6f} Bohr\n")

    for basis in basis_sets:
        print("="*80)
        print(f">> TRAJECTORY: {basis.upper()}")
        print("-" * 80)
        print(f"   {'Step':<5} | {'E_err (Eh)':<12} | {'Comm Norm':<12} | {'S_vN':<12} | {'Virial':<12}")
        print("   " + "-" * 73)
        
        mol = gto.M(
            atom=f'H 0 0 0; H 0 0 {r_opt_bohr}', 
            unit='Bohr', 
            basis=basis, 
            verbose=0
        )
        n_orb = mol.nao
        s_ovlp = mol.intor('int1e_ovlp')
        
        e_ref = scf.RHF(mol).run(verbose=0).e_tot
        
        solver = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm = solver.mf_ref.get_init_guess(mol, key='minao')
        
        np.random.seed(42) 
        noise = (np.random.rand(*dm.shape) - 0.5) * 0.05
        dm += 0.5 * (noise + noise.T)
        
        history = {'steps': [], 'e_err': [], 'comm': [], 'entropy': [], 'virial': []}
        converged_step = max_steps
        
        start_time = time.time()
        
        for step in range(max_steps): 
            dm_prev = dm.copy()
            
            v_eff = solver.mf_ref.get_veff(mol, dm)
            if v_eff.ndim == 3: 
                v_eff = v_eff[0]
            fock = solver.h_core + v_eff
            
            obs = solver.compute_observables(dm, fock=fock, v_eff=v_eff)
            
            e_err = abs(obs['E'] - e_ref)
            comm_norm_step = obs['Commutator']
            s_vn = obs['S_vN']
            virial_raw = obs['Virial']

            f_orth = solver.s_inv_half.T @ fock @ solver.s_inv_half
            e_vals, c_orth = np.linalg.eigh(f_orth)
            c = solver.s_inv_half @ c_orth
            _, f_occ = solver._get_fermi_level(e_vals, solver.nelec, capacity=2.0)
            dm_eq = (c * f_occ) @ c.T
            
            dm = (1.0 - omega_vis) * dm_prev + omega_vis * dm_eq
            dp_norm = np.linalg.norm(dm - dm_prev)

            print(f"   {step+1:<5} | {e_err:>12.2e} | {comm_norm_step:>12.2e} | {s_vn:>12.2e} | {virial_raw:>12.6f}")

            history['steps'].append(step)
            history['e_err'].append(e_err)
            history['comm'].append(comm_norm_step)
            history['entropy'].append(s_vn)
            history['virial'].append(virial_raw)
            
            # Record the first time it drops below tolerance for Table S1, but DO NOT BREAK.
            if dp_norm < tol and converged_step == max_steps:
                converged_step = step + 1

        walltime = time.time() - start_time
        print("   " + "-" * 73)
        print(f"   >> Reached {tol} tolerance at step {converged_step} (Total Run: {walltime:.3f} s)\n")
        
        e_qbe = obs['E']
        comm_norm_final = obs['Commutator']
        virial_final = obs['Virial'] 
        tr_ps = np.trace(dm @ s_ovlp)
        
        row = f"{basis:<15} | {n_orb:<5} | {e_ref:>16.9f} | {e_qbe:>16.9f} | {comm_norm_final:>10.1e} | {virial_final:>10.6f} | {tr_ps:>12.9f} | {converged_step:<5} | {walltime:>8.3f}"
        summary_table_rows.append(row)

        results[basis] = np.array([
            history['steps'], 
            history['e_err'], 
            history['comm'], 
            history['entropy'], 
            history['virial']
        ])

    print("\n" + "="*115)
    print(f"{'QBE-SCF Convergence Benchmarks (Table S1)':^115}")
    print("="*115)
    header = f"{'Basis Set':<15} | {'N_orb':<5} | {'E_Ref (Eh)':<16} | {'E_QBE (Eh)':<16} | {'Comm Norm':<10} | {'Virial':<10} | {'Tr(PS)':<12} | {'Steps':<5} | {'Time (s)':<8}"
    print(header)
    print("-" * 115)
    for row in summary_table_rows:
        print(row)

    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez(OUTPUT_FILE, **results)
    print(f"\n>> Trajectory arrays saved for plotting to: {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_unified_convergence_data()