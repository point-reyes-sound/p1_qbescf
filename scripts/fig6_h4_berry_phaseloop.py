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

# --- Configuration ---
BASIS = '6-31g'
RADIUS = 0.2
N_POINTS = 73
ANGLES = np.linspace(0, 360, N_POINTS)
T_ELEC = 0.06  # Elevated electronic temperature for thermodynamic fractionalization
NUDGE_WEIGHT = 0.10  # Symmetry-breaking seed to bypass mean-field traps

def get_h4_geometry(theta_deg, radius=RADIUS): 
    theta = np.deg2rad(theta_deg)
    a = 1.4  
    
    coords = []
    base_signs = [(1,1), (1,-1), (-1,-1), (-1,1)]
    
    for sx, sy in base_signs:
        x, y = a * sx, a * sy
        d_rect = radius * np.cos(theta)
        x += x * d_rect
        y -= y * d_rect
        d_rhomb = radius * np.sin(theta)
        x_new = x + d_rhomb * sy * a 
        y_new = y + d_rhomb * sx * a 
        coords.append((x_new, y_new))
    
    return "; ".join([f"H {x} {y} 0.0" for x, y in coords])

def generate_fig6_data():
    print("=========================================================================================================================================")
    print(f"H4 BERRY PHASE LOOP ({BASIS}) - KINETIC ERGODICITY & SPATIAL ENTROPY")
    print(f"Parameters: QBE Finite T={T_ELEC}, Radius={RADIUS} Bohr, Nudge={NUDGE_WEIGHT*100}%")
    print("=========================================================================================================================================")
    
    results = {
        'angles': ANGLES,
        'E_RHF': [], 'E_UHF': [], 'E_CCSD': [], 'E_FCI': [], 
        'E_QBE_T0': [], 'F_QBE_T': [],
        'S_config_T0': [], 'S_config_T': [], 'S_vN_T': [],
        'Phase_Step': []
    }

    print(f"{'Ang':<5} | {'E_RHF':<9} | {'E_CCSD':<9} | {'E_FCI':<9} | {'E_QBE(0)':<9} | {'S_conf(0)':<9} | {'F_QBE(T)':<9} | {'S_conf(T)':<9} | {'S_vN(T)':<9} | {'Phase(\u03C0)':<9}")
    print("-" * 125)
    
    mol_init = None
    C_init_qbe = None
    mol_prev = None
    C_prev_qbe = None
    prod_qbe = 1.0 + 0j

    for i, angle in enumerate(ANGLES):
        mol = gto.M(atom=get_h4_geometry(angle, radius=RADIUS), basis=BASIS, spin=0, symmetry=False, verbose=0)
        mol.build()
        ovlp = mol.intor_symmetric('int1e_ovlp')
        hcore = scf.hf.get_hcore(mol)
        n_occ = mol.nelectron // 2

        mf_r = scf.RHF(mol).run(verbose=0)
        dm_rhf = mf_r.make_rdm1()
        e_rhf = mf_r.e_tot
        
        mf_u = scf.UHF(mol)
        dm_guess_uhf = mf_u.get_init_guess()
        dm_guess_uhf[0][0] += 0.5  
        mf_u.kernel(dm0=dm_guess_uhf, verbose=0)
        e_uhf = mf_u.e_tot 
        dm_alpha = mf_u.make_rdm1()[0]
        
        dm_guess = (1.0 - NUDGE_WEIGHT) * dm_rhf + NUDGE_WEIGHT * (2.0 * dm_alpha)

        try:
            mycc = cc.CCSD(mf_r).run(verbose=0)
            e_ccsd = mycc.e_tot
        except Exception:
            e_ccsd = np.nan

        cisolver = fci.FCI(mf_r)
        e_fci_out, _ = cisolver.kernel(verbose=0)
        e_fci = e_fci_out[0] if isinstance(e_fci_out, (list, np.ndarray)) else e_fci_out

        # --- QBE T=0 ---
        solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm_t0_out = solver_t0.kernel(dm0=dm_guess, omega=0.5, tol=1e-7, verbose=False)
        dm_t0 = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
        
        obs_t0 = solver_t0.compute_observables(dm_t0)
        e_qbe_t0 = obs_t0['E']
        s_config_t0 = obs_t0['S_config'] # Natively in bits

        # --- QBE Finite T ---
        solver_finite = PhaseSpaceLBSolver(mol, t_elec=T_ELEC)
        dm_finite_out = solver_finite.kernel(dm0=dm_guess, omega=0.5, tol=1e-7, verbose=False)
        dm_finite = dm_finite_out[0] if isinstance(dm_finite_out, tuple) else dm_finite_out
        
        obs_finite = solver_finite.compute_observables(dm_finite)
        e_qbe_t = obs_finite['E']
        s_vn_nats = obs_finite['S_vN']
        s_config_t = obs_finite['S_config'] # Natively in bits
        
        # Calculate Free Energy explicitly using the von Neumann natural entropy
        f_qbe_t = e_qbe_t - (T_ELEC * s_vn_nats)
        
        # Convert SvN to bits for the plot output
        s_vn_t = s_vn_nats / np.log(2)

        # Retrieve vectors for phase tracking
        veff_qbe = mf_r.get_veff(mol, dm_finite)
        fock_qbe = hcore + veff_qbe
        _, mo_qbe = scipy.linalg.eigh(fock_qbe, ovlp)
        C_curr_qbe = mo_qbe[:, :n_occ]

        # --- Parallel Transport Gauge Fix ---
        if i == 0:
            mol_init = mol
            C_init_qbe = C_curr_qbe
        else:
            s_ao = gto.intor_cross('int1e_ovlp', mol_prev, mol)
            mo_ovp_qbe = np.linalg.multi_dot([C_prev_qbe.T, s_ao, C_curr_qbe])
            if np.linalg.det(mo_ovp_qbe) < 0:
                C_curr_qbe[:, 0] *= -1.0
                mo_ovp_qbe = np.linalg.multi_dot([C_prev_qbe.T, s_ao, C_curr_qbe])
            prod_qbe *= complex(np.linalg.det(mo_ovp_qbe))

        mol_prev = mol
        C_prev_qbe = C_curr_qbe
        
        current_phase = -np.imag(np.log(prod_qbe)) / np.pi

        results['E_RHF'].append(e_rhf)
        results['E_UHF'].append(e_uhf)
        results['E_CCSD'].append(e_ccsd)
        results['E_FCI'].append(e_fci)
        results['E_QBE_T0'].append(e_qbe_t0)
        results['S_config_T0'].append(s_config_t0)
        results['F_QBE_T'].append(f_qbe_t)
        results['S_config_T'].append(s_config_t)
        results['S_vN_T'].append(s_vn_t)
        results['Phase_Step'].append(current_phase)

        print(f"{angle:<5.0f} | {e_rhf:<9.5f} | {e_ccsd:<9.5f} | {e_fci:<9.5f} | {e_qbe_t0:<9.5f} | {s_config_t0:<9.4f} | {f_qbe_t:<9.5f} | {s_config_t:<9.4f} | {s_vn_t:<9.4f} | {current_phase:<9.2f}")

    # --- The Final Closure ---
    s_ao_close = gto.intor_cross('int1e_ovlp', mol_prev, mol_init)
    mo_ovp_close = np.linalg.multi_dot([C_prev_qbe.T, s_ao_close, C_init_qbe])
    prod_qbe *= complex(np.linalg.det(mo_ovp_close))
    final_berry_phase = -np.imag(np.log(prod_qbe))
    
    print("-" * 125)
    print(f">> EXACT ACCUMULATED BERRY PHASE: {final_berry_phase / np.pi:.5f} \u03C0")
    print("=========================================================================================================================================")

    results['Final_Phase'] = final_berry_phase

    # Standardized output path
    data_dir = os.path.join(project_root, 'data')
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, 'fig6_h4_berry_data.npz')
    
    save_dict = {k: np.array(v) for k, v in results.items()}
    np.savez(save_path, **save_dict)
    print(f">> Data securely saved to {save_path}")

if __name__ == "__main__":
    generate_fig6_data()