import numpy as np
import matplotlib.pyplot as plt
import os

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'fig7a_beh2_data.npz')

def set_pub_style():
    """Embeds publication-ready matplotlib settings directly."""
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'serif',
        'font.serif': ['EB Garamond', 'Times New Roman', 'serif'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'EB Garamond',
        'mathtext.it': 'EB Garamond:italic',
        'mathtext.bf': 'EB Garamond:bold',
        'axes.linewidth': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'legend.frameon': False,
        'legend.fontsize': 10
    })

def plot_fig7a():
    print(">> Plotting Figure 7 (Panel A): BeH2 Conical Intersection...")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}.")
        return

    # --- Load Data ---
    d = np.load(DATA_PATH)
    x_ang = d['x_ang']
    E_S0 = d['E_S0']
    E_S1 = d['E_S1']
    E_T0 = d['E_T0']
    E_ref = d['E_ref']
    
    T_POINTS = [0.0, 0.04, 0.06]
    E_QBE = {T: d[f'E_QBE_{T}'] for T in T_POINTS}
    
    set_pub_style()
    
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # --- Exact CAS-CI States (Background) ---
    ax.plot(x_ang, E_S0 - E_ref, color='#1f77b4', lw=1.5, label='CAS-CI $S_0$', zorder=1)
    ax.plot(x_ang, E_S1 - E_ref, color='#2ca02c', lw=1.5, label='CAS-CI $S_1$', zorder=1)
    ax.plot(x_ang, E_T0 - E_ref, color='#ff7f0e', lw=1.5, label='CAS-CI $T_0$', zorder=1)
    
    # --- Dynamically Regularized QBE Curves (Foreground) ---
    colors = ['k', '#e74c3c', '#8e44ad']  # Black, Muted Red, Prominent Bold Purple
    styles = ['--', '-', '-']
    lws = [2.0, 1.5, 2.5]  # T=0.06 is strictly thicker for prominence
    
    # EXACT CONVENTION: T=0 instead of T \approx 0
    labels = [r'QBE-SCF $T=0$', r'QBE-SCF $T=0.04\ \mathrm{Ha}$', r'QBE-SCF $T=0.06\ \mathrm{Ha}$']
    
    for T_val, col, sty, lw, lab in zip(T_POINTS, colors, styles, lws, labels):
        ax.plot(x_ang, E_QBE[T_val] - E_ref, color=col, ls=sty, lw=lw, label=lab, zorder=3)
        
    # --- Axes Formatting ---
    ax.set_xlim(0.4, 2.0)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0])
    ax.set_ylim(0.0, 0.45)
    
    ax.set_xlabel(r'Reaction Coordinate $x$ (\AA)')
    ax.set_ylabel(r'Relative Energy (Ha)')
    
    # Annotate the true Conical Intersections in Angstroms
    ax.axvline(2.600 * 0.529177, color='gray', linestyle=':', alpha=0.5, zorder=0)
    ax.axvline(2.902 * 0.529177, color='gray', linestyle=':', alpha=0.5, zorder=0)
    
    # Place (a) label
    ax.text(0.04, 0.95, '(a)', transform=ax.transAxes, fontsize=14, fontweight='bold', va='top')
    
    ax.legend(frameon=False, loc='upper left')
    plt.tight_layout()
    
    # --- Save Figure ---
    fig_dir = os.path.join(PROJECT_ROOT, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, 'Fig7a_BeH2_Energy.pdf')
    
    plt.savefig(save_path, dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300)
    print(f">> Figure successfully saved to {save_path}")

if __name__ == "__main__":
    plot_fig7a()