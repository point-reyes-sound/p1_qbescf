import numpy as np
from pyscf import gto, scf, mcscf
import os
import sys
import warnings

warnings.filterwarnings('ignore')

# --- Path Setup ---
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
X_ANG = np.linspace(0.4, 2.0, 90)
X_BOHR = X_ANG / 0.529177
T_POINTS = [0.0, 0.04, 0.06]

def get_ci_geometry(x_bohr):
    """Purvis-Bartlett parameterization for BeH2 insertion in Bohr."""
    y_bohr = 2.540 - 0.46 * x_bohr
    return f"Be 0.0 0.0 0.0; H {x_bohr} {y_bohr} 0.0; H {x_bohr} {-y_bohr} 0.0"

def generate_fig7_panel_a_data():
    print("===============================================================================")
    print(f"BeH2 CONICAL INTERSECTION ({BASIS}) - INTEGRATED CAS-CI & QBE-SCF")
    print("===============================================================================")
    
    n_pts = len(X_BOHR)
    
    # --- 1. Exact Reference Energy ---
    mol_ref = gto.M(atom=get_ci_geometry(0.0), basis=BASIS, unit='Bohr', verbose=0)
    mf_ref = scf.RHF(mol_ref).run()
    mc_ref = mcscf.CASCI(mf_ref, 12, 4).run()
    E_ref = mc_ref.e_tot[0] if isinstance(mc_ref.e_tot, (list, np.ndarray)) else mc_ref.e_tot
    print(f">> Linear H-Be-H Reference Energy (lambda=0): {E_ref:.6f} Ha\n")
    
    # --- Storage Arrays ---
    E_RHF_fwd = np.zeros(n_pts)
    E_RHF_bwd = np.zeros(n_pts)
    dm_fwd_list = []
    dm_bwd_list = []
    
    E_S0 = np.zeros(n_pts)
    E_S1 = np.zeros(n_pts)
    E_T0 = np.zeros(n_pts)
    E_QBE = {T: np.zeros(n_pts) for T in T_POINTS}
    
    # --- 2. Forward Sweep & CASCI Evaluation ---
    print(">> Sweeping Forward: Tracking Diabatic RHF 1 & CASCI(12,4)...")
    dm_fwd = None
    for i, x in enumerate(X_BOHR):
        mol = gto.M(atom=get_ci_geometry(x), basis=BASIS, unit='Bohr', verbose=0)
        mf_fwd = scf.RHF(mol)
        if dm_fwd is not None:
            mf_fwd.kernel(dm0=dm_fwd)
        else:
            mf_fwd.kernel()
        dm_fwd = mf_fwd.make_rdm1()
        E_RHF_fwd[i] = mf_fwd.e_tot
        dm_fwd_list.append(dm_fwd)
        
        # Robust CASCI on continuous forward orbitals (6 roots for Krylov stability)
        mc = mcscf.CASCI(mf_fwd, 12, 4)
        mc.fcisolver.nroots = 6
        e_tot, e_cas, civec, mo_coeff, mo_energy = mc.kernel()
        
        ss = [mc.fcisolver.spin_square(vec, 12, 4)[0] for vec in civec]
        singlets = sorted([e for e, s in zip(e_tot, ss) if s < 0.5])
        triplets = sorted([e for e, s in zip(e_tot, ss) if s > 1.5])
        
        E_S0[i] = singlets[0] if len(singlets) > 0 else np.nan
        E_S1[i] = singlets[1] if len(singlets) > 1 else np.nan
        E_T0[i] = triplets[0] if len(triplets) > 0 else np.nan

    # --- 3. Backward Sweep ---
    print(">> Sweeping Backward: Tracking Diabatic RHF 2...")
    dm_bwd = None
    for i in range(n_pts - 1, -1, -1):
        x = X_BOHR[i]
        mol = gto.M(atom=get_ci_geometry(x), basis=BASIS, unit='Bohr', verbose=0)
        mf_bwd = scf.RHF(mol)
        if dm_bwd is not None:
            mf_bwd.kernel(dm0=dm_bwd)
        else:
            mf_bwd.kernel()
        dm_bwd = mf_bwd.make_rdm1()
        E_RHF_bwd[i] = mf_bwd.e_tot
        dm_bwd_list.insert(0, dm_bwd)
        
    # --- 4. Adiabatic Filtering & QBE-SCF Execution ---
    print(">> Evaluating QBE-SCF Transport on Exact Adiabatic Cusps...")
    for i, x in enumerate(X_BOHR):
        mol = gto.M(atom=get_ci_geometry(x), basis=BASIS, unit='Bohr', verbose=0)
        mol.build()
        
        # Exact Adiabatic Minimum Filtering
        if E_RHF_fwd[i] < E_RHF_bwd[i]:
            dm_adiab = dm_fwd_list[i]
        else:
            dm_adiab = dm_bwd_list[i]
            
        for T in T_POINTS:
            try:
                solver = PhaseSpaceLBSolver(mol, t_elec=T)
                dm_lb, _ = solver.kernel(dm0=dm_adiab, omega=0.4, tol=1e-5, verbose=False)
                obs = solver.compute_observables(dm_lb)
                E_QBE[T][i] = obs['E']
            except Exception:
                E_QBE[T][i] = np.nan

    print("===============================================================================")
    
    # --- 5. Data Export ---
    data_dir = os.path.join(project_root, 'data')
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, 'fig7a_beh2_data.npz')
    
    save_dict = {
        'x_ang': X_ANG, 
        'E_S0': E_S0, 
        'E_S1': E_S1, 
        'E_T0': E_T0, 
        'E_ref': E_ref
    }
    for T in T_POINTS:
        save_dict[f'E_QBE_{T}'] = E_QBE[T]
        
    np.savez(save_path, **save_dict)
    print(f">> Consolidated data securely saved to {save_path}")

if __name__ == "__main__":
    generate_fig7_panel_a_data()