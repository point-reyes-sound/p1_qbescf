# QBE-SCF Repository Architecture & Data Flow

This document maps the exact data-flow architecture of the repository. It explicitly separates the proprietary Quantum Boltzmann Equation (`PhaseSpaceLBSolver`) physics engine from the open-source visualization suite.

## Core Dependency (The Proprietary Engine)
*   **Module:** `src/pslb_solver.py`
*   **Status:** Closed-source / Untracked
*   **Function:** Contains the core Quantum Boltzmann Equation physics, density matrix fractionalization, and kinetic scaling logic. Imported exclusively by the Phase 1 scripts.

---

## Phase 1: Data Generation (The Exporters)
These scripts are executed locally. They import the proprietary solver and external quantum chemistry libraries, run the molecular benchmarks, and export the raw physical observables into uncompressed arrays and spatial grid files.

*   **Dependencies:** `pyscf`, `numpy`, `scipy`, `src.pslb_solver`

| Generation Script | Target System | Exported Data Format | Output Destination |
| :--- | :--- | :--- | :--- |
| `fig1_convergence.py` | H3 Convergence | `.npz` arrays | `data/fig1_convergence.npz` |
| `fig2_h2_dissociation.py` | H2 Dissociation | `.npz` arrays | `data/raw/fig2_h2_dissociation.npz` |
| `fig3_h3.py` | H3 Dissociation | `.npz` arrays | `data/raw/fig3_h3_dissociation.npz` |
| `fig4_h3_spatial_nos.py` | H3 Orbitals | `.cube` volumetric files | `data/cubes/h3_p*_R*_occ*.cube` |
| `fig5_h4_rectangular_scan.py` | H4 Rectangular | `.npz` arrays | `data/h4_square_scan_631g_final.npz` |
| `fig6_h4_berry_phaseloop.py` | H4 Berry Loop | `.npz` arrays | `data/fig6_h4_berry_data.npz` |
| `fig7_panel_a_beh2.py` | BeH2 Trajectory | `.npz` arrays | `data/fig7a_beh2_data.npz` |
| `fig7_bcd_beh2.py` | BeH2 Entropies | `.npz` arrays | `data/fig7bcd_beh2_data.npz` |

---

## Phase 2: Visualization (The Consumers)
These are strictly open-source scripts executed by the master `reproduce_all.sh` file. They have no dependency on `pyscf` or the proprietary solver. They strictly load the `.npz` and `.cube` files from the `data/` directories to render the final manuscript figures.

*   **Dependencies:** `numpy`, `matplotlib.pyplot`, `PIL`, `subprocess`

| Plotting Script | Consumed Data Source | Rendered Output | Output Destination |
| :--- | :--- | :--- | :--- |
| `plot_fig1_convergence.py` | `data/fig1_convergence.npz` | 2D Line Plot | `plots/Fig1_Convergence.png` |
| `plot_fig2_h2_dissociation.py` | `data/raw/fig2_h2_dissociation.npz` | 2D Line Plot | `plots/Fig2_H2_Dissociation.png` |
| `plot_fig3_h3.py` | `data/raw/fig3_h3_dissociation.npz` | 2D Line Plot | `plots/h3_sym_dissoc...png` |
| `render_h3_nos.py` | `data/cubes/h3_p*.cube` | VMD Isosurfaces | `data/images/h3_natural_orbitals/` |
| `plot_fig5_h4_rectangular.py` | `data/h4_square_scan_631g_final.npz` | 3D Surface / Heatmap | `plots/Fig5...png` |
| `plot_fig6_h4_berryloop.py` | `data/fig6_h4_berry_data.npz` | 2D Loop / Phase Data | `plots/Fig6...png` |
| `plot_fig7a_beh2.py` | `data/fig7a_beh2_data.npz` | 2D Energy Profile | `plots/Fig7a...png` |
| `plot_fig7_composite_beh2.py` | `data/fig7bcd_beh2_data.npz` | Multi-panel Grid | `plots/Fig7_Composite.png` |
