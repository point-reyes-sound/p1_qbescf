# Data Repository: Quantum Boltzmann Equation Self-Consistent-Field for the Entropic Regularization of Mean-Field Singularities

[![J. Chem. Phys. Accepted](https://img.shields.io/badge/J.%20Chem.%20Phys.%20(Accepted%2C%202026)-Emerging%20Investigators%20Special%20Collection-10b981.svg?style=flat-square)](https://arxiv.org/abs/2608.14979)
[![arXiv:2608.14979](https://img.shields.io/badge/Preprint-arXiv%3A2608.14979-B31B1B.svg?style=flat-square)](https://arxiv.org/abs/2608.14979)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.21940451.svg)](https://doi.org/10.5281/zenodo.21940451)
[![Gate-Oxide TCAD Demo](https://img.shields.io/badge/Live%20Workstation-pointreyessound.com%2Fdemo-2563eb.svg?style=flat-square)](https://www.pointreyessound.com/demo)

**Author:** Romit Chakraborty  
**Affiliation:** [Point Reyes Sound, Inc.](https://www.pointreyessound.com), San Francisco, CA, USA  
**Publication Status:** ***Accepted for publication in The Journal of Chemical Physics (2026, Special Collection on Emerging Investigators)*** · [`arXiv:2608.14979`](https://arxiv.org/abs/2608.14979)  
**Companion Extensions:**
- **Molecules (`Q-BECK`):** [*Quantum Boltzmann Equation for Static Correlation with Cumulant Kernel Closure*](https://arxiv.org/abs/2611.17245) (`arXiv:2611.17245`, [GitHub Data](https://github.com/point-reyes-sound/qbeck-static-correlation-data))
- **Crystalline Solids (`k-Q-BECK`):** [*Quantum Boltzmann Equation for Static Correlation in Crystalline Solids*](https://arxiv.org/abs/2612.03652) (`arXiv:2612.03652`, [GitHub Data](https://github.com/point-reyes-sound/kqbe-solid-state-data))
- **Interactive Workstation &amp; Narrated Film:** [`pointreyessound.com/demo`](https://www.pointreyessound.com/demo) • [`pointreyessound.com/preview`](https://www.pointreyessound.com/preview)

## Overview
This repository contains the computational datasets supporting the manuscript "Quantum Boltzmann Equation Self-Consistent-Field for the Entropic Regularization of Mean-Field Singularities." The data includes absolute energies, decoupled entropies (configurational and von Neumann), Hessian eigenvalues, and convergence cycle counts for the molecular systems presented in the study (H2 dissociation, H3 symmetric dissociation, H4 structural degeneracies, and BeH2 conical intersection).

These datasets, along with the corresponding staging and visualization scripts, are provided to ensure full scientific reproducibility of the physical results and figures discussed in the manuscript. The interested reader may request details of the solver from the corresponding author. The paper describes its behaviour and its method of construction in detail. 

## Quickstart
To generate the publication-ready figures from the provided datasets, install the required dependencies and run the master execution script:
```bash
pip install -r requirements.txt
bash reproduce_all.sh
```

## Data Format
All data is stored in uncompressed NumPy archive format (`.npz`). The arrays can be loaded into Python using:
```python
import numpy as np
data = np.load('filename.npz')
```

## Repository Ontology & Data Dictionary
This repository is structured around a computational pipeline separating data generation from plotting logic. 

### FIG1: H2 convergence data at equilibrium
* **Generator:** `scripts/fig1_convergence.py`
* **Data State:** `data/fig1_convergence.npz`
  * **Plotting Script:** `scripts/plot_fig1_convergence.py`
  * **Figure Output:** `figures/Fig1_Convergence.png`

### FIG2: H2 Coulson Fischer Point
* **Generator:** `scripts/fig2_h2_dissociation.py`
* **Data State:** `data/raw/fig2_h2_dissociation.npz`
  * **Plotting Script:** `scripts/plot_fig2_h2_dissociation.py`
  * **Figure Output:** `figures/Fig2_H2_Dissociation.png`

### FIG3: H3 symmetric stretch at D3h
* **Generator:** `scripts/fig3_h3.py`
* **Data State:** `data/raw/fig3_h3_dissociation.npz`
  * **Plotting Script:** `scripts/plot_fig3_h3.py`
  * **Figure Output:** `figures/Fig3_H3_Dissociation.png`

### FIG4: H3 spatial natural orbitals and their configuration entropy
* **Generator:** `scripts/fig4_h3_spatial_nos.py`
* **Data State:** `data/raw/h3_qbe_spatial_no.npz`
  * *(Note: Visualization rendering scripts for the volumetric `.cube` files are intentionally omitted to minimize complex external software dependencies).*

### FIG5: H4 rectangular scan
* **Generator:** `scripts/fig5_h4_rectangular_scan.py`
* **Data State:** `data/h4_square_scan_631g_final.npz`
  * **Plotting Script:** `scripts/plot_fig5_h4_rectangular.py`
  * **Figure Output:** `figures/Fig5_H4_Rectangular.png`

### FIG6: H4 berry phase loop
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

## License and Terms of Use
The datasets and scripts within this repository are provided open-access under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
