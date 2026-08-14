import numpy as np
import matplotlib.pyplot as plt
import os

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'fig6_h4_berry_data.npz')

def set_pub_style():
    """Embeds publication-ready matplotlib settings directly."""
    plt.rcParams.update({
        'font.size': 14,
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
        'legend.fontsize': 14
    })

def plot_fig6():
    print(">> Plotting Figure 6: H4 Berry Phase Loop (Dual Entropy)...")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}. Please run generate_fig6.py first.")
        return

    d = np.load(DATA_PATH)
    angles = d['angles']
    E_RHF = d['E_RHF']
    E_CCSD = d['E_CCSD']
    E_FCI = d['E_FCI']
    E_QBE_T0 = d['E_QBE_T0']
    F_QBE_T = d['F_QBE_T']
    
    # Extract both entropies
    S_conf_T = d['S_config_T']
    S_conf_T0 = d['S_config_T0']
    
    S_vN_T = d['S_vN_T']
    S_vN_T0 = np.zeros_like(angles) 
    
    min_E = np.min(E_FCI)
    
    set_pub_style()
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})
    
    # ==========================================
    # --- Panel (a): Energy & Free Energy ---
    # ==========================================
    
    ax1.plot(angles, (E_FCI - min_E) * 1000, color='lightgray', label='FCI', lw=6.0, zorder=0, alpha=0.7)
    ax1.plot(angles, (E_RHF - min_E) * 1000, color='royalblue', linestyle='--', label='RHF', lw=2.0, zorder=1)
    ax1.plot(angles, (E_CCSD - min_E) * 1000, color='forestgreen', linestyle='-.', label='CCSD', lw=2.0, zorder=1)
    
    ax1.plot(angles, (E_QBE_T0 - min_E) * 1000, color='black', linestyle='-', marker='o', 
             markerfacecolor='white', markeredgecolor='black', markersize=4, 
             label=r'$E_{\mathrm{QBE}}$ ($T=0$)', lw=1.5, zorder=2)
             
    ax1.plot(angles, (F_QBE_T - min_E) * 1000, color='crimson', linestyle='-', marker='o', 
             markerfacecolor='crimson', markeredgecolor='crimson', markersize=3, 
             label=r'$F_{\mathrm{QBE}}$ ($T=0.06\ \mathrm{Ha}$)', lw=1.5, zorder=3)
    
    ax1.set_ylabel(r'Relative Energy (m$E_h$)')
    ax1.grid(True, linestyle=':', alpha=0.5, color='gray')
    
    # Anchored optimally in the vertical valley above the CCSD curve
    ax1.legend(loc='center', bbox_to_anchor=(0.5, 0.22), ncol=3, frameon=False, fontsize=13)
    ax1.text(0.02, 0.95, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # ==========================================
    # --- Panel (b): Dual Entropy ---
    # ==========================================
    
    ax2.plot(angles, S_vN_T, color='darkorange', lw=2.5, linestyle='-', label=r'$S_{\mathrm{vN}}$ ($T=0.06\ \mathrm{Ha}$)')
    ax2.plot(angles, S_conf_T, color='rebeccapurple', lw=2.5, linestyle='-', label=r'$S_{\mathrm{conf}}$ ($T=0.06\ \mathrm{Ha}$)')
    
    ax2.plot(angles, S_vN_T0, color='dimgray', lw=1.5, linestyle=':', alpha=0.8, label=r'$S_{\mathrm{vN}}$ ($T=0$)')
    ax2.plot(angles, S_conf_T0, color='gray', lw=1.5, linestyle='--', alpha=0.8, label=r'$S_{\mathrm{conf}}$ ($T=0$)')
    
    ax2.set_xlabel(r'Loop Angle $\theta$ (degrees)')
    ax2.set_ylabel(r'Entropy $S$ (Bits)')
    
    max_s = np.max(S_vN_T)
    ax2.set_ylim(-0.2, max_s + 1.0)
    
    ax2.grid(True, linestyle=':', alpha=0.5, color='gray')
    
    # Anchored precisely in the bottom channel (between y=0 and the purple trough at y=1.9)
    ax2.legend(loc='center', bbox_to_anchor=(0.5, 0.12), ncol=2, frameon=False, fontsize=13)
    ax2.text(0.02, 0.95, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
    
    ax2.axvline(90, color='black', linestyle='--', alpha=0.2)
    ax2.axvline(270, color='black', linestyle='--', alpha=0.2)
    
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.05)
    
    # Save cleanly to a figures directory
    fig_dir = os.path.join(PROJECT_ROOT, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, 'Fig6_H4_Berry.png')
    
    plt.savefig(save_path, dpi=300)
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300)
    print(f">> Figure successfully saved to {save_path}")

if __name__ == "__main__":
    plot_fig6()