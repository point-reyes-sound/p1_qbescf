import numpy as np
import matplotlib.pyplot as plt
import os

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_FILE = os.path.join(PROJECT_ROOT, 'data', 'fig1_convergence.npz')
PLOT_FILE = os.path.join(PROJECT_ROOT, 'figures', 'Fig1_Convergence.png')

# Style Constants
LABELS = [
    'STO-3G', 
    '6-31G', 
    'cc-pVDZ', 
    'aug-cc-pVTZ', 
    'aug-cc-pVQZ', 
    'aug-cc-pV5Z', 
    'aug-cc-pV6Z'
]

COLORS = [
    '#e74c3c', # Red
    '#f39c12', # Orange
    '#2ecc71', # Green
    '#2980b9', # Blue
    '#1abc9c', # Turquoise (QZ)
    '#8e44ad', # Purple
    '#34495e'  # Dark Slate
]

BASIS_KEYS = [
    'sto-3g', 
    '6-31g', 
    'cc-pvdz', 
    'aug-cc-pvtz', 
    'aug-cc-pvqz', 
    'aug-cc-pv5z', 
    'aug-cc-pv6z'
]

def plot_figure():
    print(">> Generating Figure 1 (Convergence Dynamics)...")
    
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found at {DATA_FILE}")
        return

    # Load Data
    raw_data = np.load(DATA_FILE)
    
    # Setup Figure (4 Panels)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax_list = axes.flatten()
    panel_labels = ['(a)', '(b)', '(c)', '(d)']
    
    # Cut off at 40 iterations to focus on the active convergence region
    MAX_STEP = 40
    
    for i, basis in enumerate(BASIS_KEYS):
        if basis not in raw_data: 
            continue
            
        d = raw_data[basis]
        steps = d[0]
        
        # Clip zeros at machine epsilon to prevent math domain errors on log plots
        e_err = np.clip(d[1], 1e-16, None)
        comm_err = np.clip(d[2], 1e-16, None)
        entropy = np.clip(np.abs(d[3]), 1e-16, None)
        
        ax_list[0].semilogy(steps, e_err, label=LABELS[i], color=COLORS[i], linewidth=1.5)
        ax_list[1].semilogy(steps, comm_err, label=LABELS[i], color=COLORS[i], linewidth=1.5)
        ax_list[2].semilogy(steps, entropy, label=LABELS[i], color=COLORS[i], linewidth=1.5)
        
        virial_error = 1.0 - d[4]
        ax_list[3].plot(steps, virial_error, label=LABELS[i], color=COLORS[i], linewidth=1.5)

    # --- FORMATTING ---
    ax_list[0].set_ylabel(r'$|E_{\mathrm{QBE-SCF}} - E_{\mathrm{Ref}}|$ (Ha)', fontsize=12)
    ax_list[0].legend(frameon=True, fontsize=10, loc='upper right')
    
    ax_list[1].set_ylabel(r'$||\mathbf{F}\mathbf{P} - \mathbf{P}\mathbf{F}||$', fontsize=12)
    
    # Panel C: Clean, published-ready label
    ax_list[2].set_ylabel(r'Entropy ($S_{\mathrm{vN}}$)', fontsize=12)
    ax_list[2].set_xlabel('Cycle', fontsize=12)
    
    ax_list[3].set_ylabel(r'$1 + \langle V \rangle / 2\langle T \rangle$', fontsize=12)
    ax_list[3].set_xlabel('Cycle', fontsize=12)
    ax_list[3].set_yscale('symlog', linthresh=1e-5)
    ax_list[3].axhline(0.0, c='k', ls=':', alpha=0.5)

    for i, ax in enumerate(ax_list):
        ax.text(-0.1, 0.95, panel_labels[i], transform=ax.transAxes,
                fontsize=16, va='bottom', ha='right')
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_xlim(0, MAX_STEP)

    # Deep limits for full machine-precision run
    ax_list[0].set_ylim(1e-16, 5e0)
    ax_list[1].set_ylim(1e-16, 5e1)
    ax_list[2].set_ylim(1e-16, 1e2)
    ax_list[3].set_ylim(-2e0, 2e0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(PLOT_FILE), exist_ok=True)
    plt.savefig(PLOT_FILE, dpi=300)
    print(f"\n>> Figure 1 successfully saved to: {PLOT_FILE}")

if __name__ == "__main__":
    plot_figure()