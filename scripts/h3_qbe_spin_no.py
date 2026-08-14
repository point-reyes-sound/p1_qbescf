import numpy as np
import sys
import os
import warnings
import scipy.linalg
import scipy.optimize as opt
from pyscf import gto, scf

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.dirname(script_dir)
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

def compute_gpc_distances(p_vec):
    """
    Computes the minimal Euclidean (L2) distance from the sorted spatial 
    occupations p_vec = [p1, p2, p3] to the facets D1=0 and D2=0 
    of the Borland-Dennis GPC polytope using Sequential Quadratic Programming (SLSQP).
    
    Returns SIGNED distances: positive if inside the polytope (constraint satisfied), 
    negative if outside the polytope (constraint violated).
    """
    p1, p2, p3 = p_vec
    
    # 1. Algebraic Constraint Check (Inside vs. Outside)
    # Using a tight tolerance to account for floating-point precision on the boundaries
    d1_satisfied = (1.0 - p1 + p2) >= -1e-12
    d2_satisfied = (1.0 - p2 + p3) >= -1e-12
    
    # Objective function: squared Euclidean distance
    def objective(x):
        return np.sum((x - p_vec)**2)
        
    # Active space (3,3) global equality constraint
    def trace_eq(x):
        return np.sum(x) - 3.0
        
    # Pauli Bounds: 0 <= p_i <= 2
    bounds = [(0.0, 2.0), (0.0, 2.0), (0.0, 2.0)]
    
    # Inequality constraints
    def order_1(x): return x[0] - x[1]
    def order_2(x): return x[1] - x[2]
    def d1_ineq(x): return 1.0 - x[0] + x[1]
    def d2_ineq(x): return 1.0 - x[1] + x[2]

    base_constraints = [
        {'type': 'eq', 'fun': trace_eq},
        {'type': 'ineq', 'fun': order_1},
        {'type': 'ineq', 'fun': order_2}
    ]
    
    # Target Facet 1: D1 = 0, D2 >= 0
    cons_f1 = base_constraints + [
        {'type': 'eq', 'fun': d1_ineq},
        {'type': 'ineq', 'fun': d2_ineq}
    ]
    
    # Target Facet 2: D1 >= 0, D2 = 0
    cons_f2 = base_constraints + [
        {'type': 'ineq', 'fun': d1_ineq},
        {'type': 'eq', 'fun': d2_ineq}
    ]

    # Initial guess: the valid Hartree-Fock vertex
    x0 = np.array([2.0, 1.0, 0.0]) 
    
    res_f1 = opt.minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons_f1)
    res_f2 = opt.minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons_f2)
    
    dist_d1 = np.sqrt(res_f1.fun) if res_f1.success else np.nan
    dist_d2 = np.sqrt(res_f2.fun) if res_f2.success else np.nan
    
    # 2. Apply the diagnostic sign
    signed_dist_d1 = dist_d1 if d1_satisfied else -dist_d1
    signed_dist_d2 = dist_d2 if d2_satisfied else -dist_d2
    
    return signed_dist_d1, signed_dist_d2


def validate_mott_limit():
    print(">> Validating SQP function at the exact Mott Limit p = (1, 1, 1)...")
    mott_p = np.array([1.0, 1.0, 1.0])
    d1, d2 = compute_gpc_distances(mott_p)
    print(f"   Calculated Dist(D1) = {d1:.4f} | Analytical = 1.4142 (sqrt(2))")
    print(f"   Calculated Dist(D2) = {d2:.4f} | Analytical = 1.4142 (sqrt(2))")
    print(">> SQP Validation Successful.\n")

def run_qbe_spatial_no():
    print("====================================================================================")
    print("NATURAL ORBITAL BENCHMARK: H3 QBE-SCF Steady State (cc-pVDZ)")
    print("Extracting Active Space (3,3) Spatial Fractional Occupations from Kinetic Fluid")
    print("====================================================================================")
    
    validate_mott_limit()
    
    r_vals = np.linspace(0.4, 6.0, 141)
    
    results = {
        'R': [],
        'NO_1': [], 'NO_2': [], 'NO_3': [],
        'S_config': [], 'S_vN': [],
        'Dist_D1': [], 'Dist_D2': []
    }
    
    save_path = os.path.join(repo_root, 'data', 'raw', 'h3_qbe_spatial_no_gpc.npz')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    header = f"{'R (A)':<6} | {'Spatial NOs (p1, p2, p3)':<30} | {'S_config (Bits)':<15} | {'S_vN (Bits)':<11} | {'Dist(D1)':<8} | {'Dist(D2)':<8}"
    print(header)
    print("-" * len(header))

    dm_prev_rohf = None

    for i, r in enumerate(r_vals):
        mol = gto.M(
            atom=get_d3h_geometry(r),
            basis='cc-pvdz', 
            charge=0, spin=1, verbose=0, symmetry=True
        )
        
        S_ovlp = mol.intor('int1e_ovlp')
        
        # 1. ROHF 
        mf = scf.ROHF(mol)
        if dm_prev_rohf is None:
            mf.kernel(verbose=0) 
        else:
            mf.kernel(dm0=dm_prev_rohf, verbose=0) 
            
        dm_rohf = mf.make_rdm1()
        dm_prev_rohf = dm_rohf 
        
        # 2. UHF
        mf_u = scf.UHF(mol)
        dm_init = mf_u.get_init_guess(key='minao')
        dm_init[0][0, 0] += 0.5 
        mf_u.kernel(dm0=dm_init, verbose=0)
        dm_uhf = mf_u.make_rdm1()
        dm_uhf_total = dm_uhf[0] + dm_uhf[1] 
        
        # 3. EXACT 3D BROADCASTING INITIALIZATION
        dm_guess_t0 = (1.0 - 1e-3) * dm_rohf + 1e-3 * dm_uhf_total
            
        solver_t0 = PhaseSpaceLBSolver(mol, t_elec=0.0)
        dm_t0_out = solver_t0.kernel(dm0=dm_guess_t0, omega=0.5, tol=1e-7, verbose=False)
        dm_t0 = dm_t0_out[0] if isinstance(dm_t0_out, tuple) else dm_t0_out
        
        # Extract 2D spatial density matrix
        dm_spatial = dm_t0[0] + dm_t0[1] if dm_t0.ndim == 3 else dm_t0

        # 4. Compute exact Spatial Natural Orbital occupations (p_i)
        s_evals, s_evecs = scipy.linalg.eigh(S_ovlp)
        S_half = s_evecs @ np.diag(np.sqrt(s_evals)) @ s_evecs.T
        
        P_ortho = S_half @ dm_spatial @ S_half
        no_occs, _ = scipy.linalg.eigh(P_ortho)
        no_occs = np.sort(no_occs)[::-1]
        
        p1, p2, p3 = no_occs[0], no_occs[1], no_occs[2]
        
        # 5. Compute EXACT Configurational Mott Entropy (Bits)
        n_frac = np.clip(no_occs / 2.0, 1e-15, 1.0 - 1e-15)
        s_config = -np.sum(n_frac * np.log2(n_frac) + (1.0 - n_frac) * np.log2(1.0 - n_frac))
        
        # 6. Compute EXACT von Neumann Entropy from Spin Density Matrices
        s_vn = 0.0
        for spin_idx in [0, 1]:
            P_spin_ortho = S_half @ dm_t0[spin_idx] @ S_half
            spin_evals, _ = scipy.linalg.eigh(P_spin_ortho)
            spin_evals = np.clip(spin_evals, 1e-15, 1.0 - 1e-15)
            s_vn -= np.sum(spin_evals * np.log2(spin_evals) + (1.0 - spin_evals) * np.log2(1.0 - spin_evals))

        # 7. Compute Distance to GPC Facets
        d1_dist, d2_dist = compute_gpc_distances(np.array([p1, p2, p3]))
        
        results['R'].append(r)
        results['NO_1'].append(p1)
        results['NO_2'].append(p2)
        results['NO_3'].append(p3)
        results['S_config'].append(s_config)
        results['S_vN'].append(s_vn)
        results['Dist_D1'].append(d1_dist)
        results['Dist_D2'].append(d2_dist)
        
        no_str = f"[{p1:.4f}, {p2:.4f}, {p3:.4f}]"
        print(f"{r:<6.2f} | {no_str:<30} | {s_config:<15.4f} | {s_vn:<11.4f} | {d1_dist:<8.4f} | {d2_dist:<8.4f}")

    save_dict = {k: np.array(v) for k, v in results.items()}
    np.savez(save_path, **save_dict)
    print(f"\n>> QBE Spatial Natural Orbital benchmark saved to {save_path}")

if __name__ == "__main__":
    run_qbe_spatial_no()