import numpy as np
from pyscf import gto, scf, dft
import sys
import os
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
# 4K Definition Grid
X_ANG = np.linspace(0.4, 2.0, 400)       
X_POINTS = X_ANG / 0.529177 # Converted to Bohr for the internal geometry 
T_POINTS = np.linspace(0.0, 0.10, 400)      

def get_ci_geometry(x):
    y = 2.540 - 0.46 * x
    return f"Be 0.0 0.0 0.0; H {x} {y} 0.0; H {x} {-y} 0.0"

def compute_1d_wigner(mol, dm, grid_range=(-4, 4), grid_pts=128):
    q_vals = np.linspace(grid_range[0], grid_range[1], grid_pts)
    s_vals = np.linspace(-6.0, 6.0, grid_pts)
    
    ci_x_geom = 2.6
    idx = 0
    coords_1 = np.zeros((len(q_vals) * len(s_vals), 3))
    coords_2 = np.zeros((len(q_vals) * len(s_vals), 3))
    
    for i, q in enumerate(q_vals):
        for j, s in enumerate(s_vals):
            coords_1[idx] = [ci_x_geom, q - s/2, 0.0]
            coords_2[idx] = [ci_x_geom, q + s/2, 0.0]
            idx += 1
            
    ao1 = mol.eval_gto('GTOval', coords_1)
    ao2 = mol.eval_gto('GTOval', coords_2)
    
    rho_vec = np.einsum('ia,ab,ib->i', ao1, dm, ao2)
    rho_qs = rho_vec.reshape((len(q_vals), len(s_vals)))
    
    W_qk = np.fft.fftshift(np.fft.fft(rho_qs, axis=1), axes=1)
    k_vals = np.fft.fftshift(np.fft.fftfreq(len(s_vals), d=(s_vals[1]-s_vals[0]))) * 2 * np.pi
    
    return q_vals, k_vals, W_qk.real

def generate_fig7_bcd_data():
    print("===============================================================================")
    print(f"BeH2 CONICAL INTERSECTION ({BASIS}) - HIGH-DEF PHASE SCAN (400x400)")
    print("===============================================================================")
    
    n_pts = len(X_POINTS)
    E_fwd = np.zeros(n_pts)
    E_bwd = np.zeros(n_pts)
    dm_fwd_list = []
    dm_bwd_list = [None] * n_pts
    
    # --- 1. Forward Diabatic Sweep ---
    print(">> Pre-computing Forward Diabatic Sweep...")
    dm = None
    for i, x in enumerate(X_POINTS):
        mol = gto.M(atom=get_ci_geometry(x), unit='Bohr', basis=BASIS, verbose=0)
        mf = scf.RHF(mol)
        if dm is not None:
            mf.kernel(dm0=dm)
        else:
            mf.kernel()
        dm = mf.make_rdm1()
        dm_fwd_list.append(dm)
        E_fwd[i] = mf.e_tot

    # --- 2. Backward Diabatic Sweep ---
    print(">> Pre-computing Backward Diabatic Sweep...")
    dm = None
    for i in range(n_pts - 1, -1, -1):
        x = X_POINTS[i]
        mol = gto.M(atom=get_ci_geometry(x), unit='Bohr', basis=BASIS, verbose=0)
        mf = scf.RHF(mol)
        if dm is not None:
            mf.kernel(dm0=dm)
        else:
            mf.kernel()
        dm = mf.make_rdm1()
        dm_bwd_list[i] = dm
        E_bwd[i] = mf.e_tot

    # --- 3. Adiabatic Minimum Filtering ---
    dm_adiab_list = []
    for i in range(n_pts):
        if E_fwd[i] < E_bwd[i]:
            dm_adiab_list.append(dm_fwd_list[i])
        else:
            dm_adiab_list.append(dm_bwd_list[i])

    # --- 4. Main QBE-SCF Phase Scan ---
    print(">> Evaluating Phase Space Transport...")
    S_map = np.zeros((len(T_POINTS), len(X_POINTS)))
    E_map = np.zeros((len(T_POINTS), len(X_POINTS)))
    
    ci_target_x = 2.6 # In Bohr
    ci_idx = np.argmin(np.abs(X_POINTS - ci_target_x))
    
    dm_rhf_ci = dm_adiab_list[ci_idx]
    mol_ci = gto.M(atom=get_ci_geometry(X_POINTS[ci_idx]), unit='Bohr', basis=BASIS, verbose=0)
    mol_ci.build()
    
    dm_lb_ci = None 
    captured_T = 0.0

    for i, x in enumerate(X_POINTS):
        if i % 20 == 0: print(f"   Scanning x={X_ANG[i]:.3f} \u00C5 ({i}/{len(X_POINTS)})...")
        
        mol = gto.M(atom=get_ci_geometry(x), unit='Bohr', basis=BASIS, verbose=0)
        mol.build()
        dm_ref = dm_adiab_list[i]

        for j, T in enumerate(T_POINTS):
            try:
                solver = PhaseSpaceLBSolver(mol, t_elec=T)
                dm_lb, _ = solver.kernel(dm0=dm_ref, omega=0.4, tol=1e-5, verbose=False)
                obs = solver.compute_observables(dm_lb)
                
                # INTEGRATING v6.0 SOLVER KEYS
                S_map[j, i] = obs['S_config']
                E_map[j, i] = obs['E']
                
                # Capture Density exactly at the CI for the Wigner/Spatial Panels
                if i == ci_idx and np.isclose(T, 0.06, atol=0.0005):
                    dm_lb_ci = dm_lb
                    captured_T = T
            except:
                S_map[j, i] = np.nan
                E_map[j, i] = np.nan

    if dm_lb_ci is None:
         print("   Warning: Exact target density not found. Using fallback.")
         dm_lb_ci = dm_rhf_ci

    # --- 5. Compute 2D Spatial & Phase Maps ---
    print(f">> Computing Spatial Maps for T={captured_T:.3f}...")
    y_grid = np.linspace(-3.0, 3.0, 100)
    z_grid = np.linspace(-2.0, 2.0, 100)
    Y, Z = np.meshgrid(y_grid, z_grid)
    X_grid = np.full_like(Y, ci_target_x)
    coords = np.vstack([X_grid.ravel(), Y.ravel(), Z.ravel()]).T
    
    ao = mol_ci.eval_gto('GTOval', coords)
    rho_rhf = dft.numint.eval_rho(mol_ci, ao, dm_rhf_ci).reshape(Y.shape)
    rho_lb = dft.numint.eval_rho(mol_ci, ao, dm_lb_ci).reshape(Y.shape)
    rho_diff = rho_lb - rho_rhf
    
    q, k, W_lb = compute_1d_wigner(mol_ci, dm_lb_ci)

    # --- 6. Data Export ---
    data_dir = os.path.join(project_root, 'data')
    os.makedirs(data_dir, exist_ok=True)
    save_path = os.path.join(data_dir, 'fig7bcd_beh2_data.npz')
    
    np.savez(save_path, x_ang=X_ANG, t=T_POINTS, S=S_map, E=E_map,
             Y=Y, Z=Z, rho_diff=rho_diff, q=q, k=k, W_lb=W_lb,
             captured_T=captured_T)
    print("===============================================================================")
    print(f">> High-Def Phase Data securely saved to {save_path}")

if __name__ == "__main__":
    generate_fig7_bcd_data()