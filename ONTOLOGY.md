# Repository Ontology

Explicit mapping of the QBE-SCF data pipeline.

### FIG1: H2 convergence data at equilibrium.
* **Generator:** `scripts/fig1_convergence.py`
* **Data State:** `data/fig1_convergence.npz`
  * **Plotting Script:** `scripts/plot_fig1_convergence.py`
  * **Figure Output:** `figures/Fig1_Convergence.png`

### FIG2: H2 Coulson Fischer Point.
* **Generator:** `scripts/fig2_h2_dissociation.py`
* **Data State:** `data/raw/fig2_h2_dissociation.npz`
  * **Plotting Script:** `scripts/plot_fig2_h2_dissociation.py`
  * **Figure Output:** `figures/Fig2_H2_Dissociation.png`

### FIG3: H3 symmetric stretch at D3h.
* **Generator:** `scripts/fig3_h3.py`
* **Data State:** `data/raw/fig3_h3_dissociation.npz`
  * **Plotting Script:** `scripts/plot_fig3_h3.py`
  * **Figure Output:** `figures/Fig3_H3_Dissociation.png`

### FIG4: H3 spatial natural orbitals and their configuration entropy
* **Generator:** `scripts/fig4_h3_spatial_nos.py`
* **Data State:** `data/raw/h3_qbe_spatial_no.npz`

### FIG5: H4 rectangular scan.
* **Generator:** `scripts/fig5_h4_rectangular_scan.py`
* **Data State:** `data/h4_square_scan_631g_final.npz`
  * **Plotting Script:** `scripts/plot_fig5_h4_rectangular.py`
  * **Figure Output:** `figures/Fig5_H4_Rectangular.png`

### FIG6: H4 berry phase loop.
* **Generator:** `scripts/fig6_h4_berry_phaseloop.py`
* **Data State:** `data/fig6_h4_berry_data.npz`
  * **Plotting Script:** `scripts/plot_fig6_h4_berryloop.py`
  * **Figure Output:** `figures/Fig6_H4_Berry.png`

### FIG7A: Entropic regularisation of the BeH2 conical intersection
* **Generator:** `scripts/fig7_panel_a_beh2.py`
* **Data State:** `data/fig7a_beh2_data.npz`
  * **Plotting Script:** `scripts/plot_fig7_composite_beh2.py`
  * **Figure Output:** `figures/Fig7_Composite_BeH2.png`

### FIG7BCD: Entropic regularisation of the BeH2 conical intersection
* **Generator:** `scripts/fig7_bcd_beh2.py`
* **Data State:** `data/fig7bcd_beh2_data.npz`
  * **Plotting Script:** `scripts/plot_fig7_composite_beh2.py`
  * **Figure Output:** `figures/Fig7_Composite_BeH2.png`

