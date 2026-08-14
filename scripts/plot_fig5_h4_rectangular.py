import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
# Updated to read from the newly generated data source
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'h4_square_scan_631g_final.npz')

# --- Inject Publication Style Directly ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['EB Garamond', 'Times New Roman', 'serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'legend.fontsize': 11,
    'lines.linewidth': 1.5,
    # Force MathText to use EB Garamond
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'EB Garamond',
    'mathtext.it': 'EB Garamond:italic',
    'mathtext.bf': 'EB Garamond:bold',
    # PDF/PS export settings
    'pdf.fonttype': 42,
    'ps.fonttype': 42
})

def plot_h4_631g_unified():
    print(">> Plotting Final Congruent Two-Panel H4 Landscape (6-31G)...")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}.")
        return

    # Load updated data keys
    d = np.load(DATA_PATH)
    Ry = d['Ry']
    
    E_RHF = d['E_RHF']
    E_CCSD = d['E_CCSD']
    E_FCI = d['E_FCI']
    E_QBE_T0 = d['E_QBE_T0']
    F_QBE_T06 = d['F_QBE_T06']
    
    S_config_T0 = d['S_config_T0']
    S_vN_T0 = d['S_vN_T0']
    S_config_T06 = d['S_config_T06']
    S_vN_T06 = d['S_vN_T06']
    
    min_E = np.min(E_FCI)
    
    # Create 2-panel figure sharing x-axis
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [2, 1.2]})
    
    # ==========================================
    # --- Panel (a): Relative Energy Curves ---
    # ==========================================
    
    # 1. FCI
    ax1.plot(Ry, E_FCI - min_E, color='lightgray', label='FCI', lw=4.0, zorder=0, alpha=0.7)
    
    # 2. RHF
    ax1.plot(Ry, E_RHF - min_E, color='royalblue', linestyle='--', label='RHF', lw=1.5, zorder=1)
    
    # 3. CCSD
    ax1.plot(Ry, E_CCSD - min_E, color='forestgreen', linestyle='-.', label='CCSD', lw=1.5, zorder=2)
    
    # 4. QBE-SCF (T=0)
    ax1.plot(Ry, E_QBE_T0 - min_E, color='black', linestyle='-', marker='o', 
             markerfacecolor='white', markeredgecolor='black', markersize=4.5, 
             label=r'$E_{\mathrm{QBE}}$ ($T=0$)', lw=1.2, zorder=3)
             
    # 5. QBE-SCF (T=0.06 Ha)
    ax1.plot(Ry, F_QBE_T06 - min_E, color='crimson', linestyle='-', marker='o', 
             markerfacecolor='crimson', markeredgecolor='crimson', markersize=3.5, 
             label=r'$F_{\mathrm{QBE}}$ ($T=0.06\ \mathrm{Ha}$)', lw=1.2, zorder=4)
    
    ax1.set_ylabel(r'Relative Energy ($E_h$)')
    ax1.grid(True, linestyle=':', alpha=0.5, color='gray')
    
    # Legend
    ax1.legend(loc='lower left', bbox_to_anchor=(0.02, 0.02), ncol=2, frameon=False, fontsize=12)
    
    # Panel Label (a)
    ax1.text(0.02, 0.95, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # ==========================================
    # --- Panel (b): Dual Entropy Traces ---
    # ==========================================
    
    color_s_main = 'rebeccapurple'
    color_s_vn = 'gray'
    
    # T=0.06 Ha Traces
    ax2.plot(Ry, S_config_T06, color=color_s_main, lw=1.5, label=r'$S_{\mathrm{conf}}$ ($T=0.06\ \mathrm{Ha}$)')
    ax2.plot(Ry, S_vN_T06, color=color_s_vn, lw=1.5, linestyle='-.', label=r'$S_{\mathrm{vN}}$ ($T=0.06\ \mathrm{Ha}$)')
    
    # T=0 Traces (Visually layered to distinguish overlapping exact zeroes)
    ax2.plot(Ry, S_vN_T0, color=color_s_vn, lw=3.0, linestyle='--', alpha=0.4, label=r'$S_{\mathrm{vN}}$ ($T=0$)')
    ax2.plot(Ry, S_config_T0, color=color_s_main, lw=1.5, linestyle=':', alpha=1.0, label=r'$S_{\mathrm{conf}}$ ($T=0$)')
    
    ax2.set_xlabel(r'Rectangular Dimension $R_y$ ($\mathrm{\AA}$) [Fixed $R_x=1.0$]')
    ax2.set_ylabel(r'Entropy $S$ (Bits)')
    
    ax2.grid(True, linestyle=':', alpha=0.5, color='gray')
    
    # Dynamically bound the Y-axis to accommodate the peak
    max_s = max(np.max(S_config_T06), np.max(S_vN_T06))
    y_padding = max_s * 0.15 if max_s > 0 else 0.1
    ax2.set_ylim(-0.05, max_s + y_padding)
    
    # Fixed Legend Alignment
    ax2.legend(loc='lower center', frameon=False, 
               fontsize=11, ncol=2, columnspacing=1.5, handlelength=2.5)
    
    # Panel Label (b)
    ax2.text(0.02, 0.95, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Alignment markers at the degeneracy cusp
    for ax in [ax1, ax2]:
        ax.axvline(1.0, color='gray', linestyle=':', alpha=0.5, lw=1.0)
    
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.05)
    
    # Save output to the figures directory with consistent naming
    save_path = os.path.join(PROJECT_ROOT, 'figures', 'Fig5_H4_Rectangular.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Save PDF copy
    pdf_path = save_path.replace('.png', '.pdf')
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight')
    
    print(f">> Figure successfully saved to {save_path} and {pdf_path}")

if __name__ == "__main__":
    plot_h4_631g_unified()