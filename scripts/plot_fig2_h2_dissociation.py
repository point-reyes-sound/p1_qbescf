import numpy as np
import matplotlib.pyplot as plt
import os

def plot_h2_dissociation_unified():
    print(">> Generating Figure 2 (H2 Dissociation Curve with T=0.06 Ha)...")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    
    # Updated to pull from the newly renamed data source
    data_path = os.path.join(repo_root, 'data', 'raw', 'fig2_h2_dissociation.npz')
    
    # Updated output destination to 'figures' instead of 'plots'
    plot_path = os.path.join(repo_root, 'figures', 'Fig2_H2_Dissociation.png')

    if not os.path.exists(data_path):
        print(f"Error: Data not found at {data_path}")
        return

    # Load Data
    data = np.load(data_path)
    R = data['R']
    e_rhf = data['E_RHF']
    e_uhf = data['E_UHF_Perturbed']
    e_fci = data['E_FCI']
    e_ccsd = data['E_CCSD']
    e_qbe_t0 = data['E_QBE_T0']
    f_qbe_t06 = data['F_QBE_T06']
    s_conf_t0 = data['S_Conf_T0']
    s_conf_t06 = data['S_Conf_T06']
    s_vn_t06_bits = data['S_vN_T06']
    s_vn_t0_bits = data['S_vN_T0']

    # Convert to Relative Energy (Eh) using the exact FCI minimum
    min_E = np.min(e_fci)
    rel_rhf = e_rhf - min_E
    rel_uhf = e_uhf - min_E
    rel_fci = e_fci - min_E
    rel_ccsd = e_ccsd - min_E
    rel_qbe_t0 = e_qbe_t0 - min_E
    rel_f_qbe_t06 = f_qbe_t06 - min_E

    # Identify Coulson-Fischer Point
    cf_idx = np.where(e_uhf < e_rhf - 1e-5)[0]
    cf_point = R[cf_idx[0]] if len(cf_idx) > 0 else 1.21 

    # Global Plot Settings
    plt.rcParams.update({
        'font.size': 14,
        'font.family': 'serif',
        'font.serif': ['EB Garamond'], 
        'mathtext.fontset': 'custom',  
        'mathtext.rm': 'EB Garamond',  
        'mathtext.it': 'EB Garamond:italic', 
        'mathtext.bf': 'EB Garamond:bold',   
        'axes.linewidth': 1.2,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'legend.frameon': False,
        'legend.fontsize': 12
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
    fig.subplots_adjust(hspace=0.1) 

    # --- TOP PANEL: RELATIVE ENERGIES ---
    ax1.plot(R, rel_fci, color='#e0e0e0', linestyle='-', linewidth=6, label='FCI')
    ax1.plot(R, rel_ccsd, color='#2E8B57', linestyle='-.', linewidth=2.5, label='CCSD')
    
    # Interleaved Markers: Starts at index 0, steps by 8
    ax1.plot(R, rel_qbe_t0, color='k', linestyle='-', linewidth=1.5, marker='o', 
             mfc='none', mec='k', mew=1.5, markersize=6, markevery=(0, 8), label=r'$E_{\mathrm{QBE}}$ ($T=0$)')
    
    ax1.plot(R, rel_rhf, color='#4169E1', linestyle='--', linewidth=2.5, label='RHF')
    ax1.plot(R, rel_uhf, color='#D2691E', linestyle=':', linewidth=3.0, label='UHF')
    
    # Interleaved Markers: Starts at index 4, steps by 8
    ax1.plot(R, rel_f_qbe_t06, color='#E91E63', linestyle='--', linewidth=1.5, marker='s', 
             mfc='none', mec='#E91E63', mew=1.5, markersize=6, markevery=(4, 8), label=r'$F_{\mathrm{QBE}}$ ($T=0.06\ \mathrm{Ha}$)')

    ax1.set_ylabel(r'Relative Energy ($E_h$)', fontsize=15)
    ax1.set_ylim(-0.02, 0.48) # Clear upper bounds for legend
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 0.98), ncol=3, columnspacing=1.0)

    # Panel Label a)
    ax1.text(-0.08, 0.95, 'a)', transform=ax1.transAxes, fontsize=16, fontweight='bold')

    # --- BOTTOM PANEL: DUAL ENTROPY ---
    ax2.plot(R, s_conf_t0, color='#673AB7', linestyle='-', linewidth=1.5, label=r'$S_{\mathrm{config}}$ ($T=0$)')
    ax2.plot(R, s_conf_t06, color='#E91E63', linestyle='--', linewidth=1.5, label=r'$S_{\mathrm{config}}$ ($T=0.06\ \mathrm{Ha}$)')
    
    ax2.plot(R, s_vn_t06_bits, color='gray', linestyle='-.', linewidth=2.0, label=r'$S_{\mathrm{vN}}$ ($T=0.06\ \mathrm{Ha}$)')
    ax2.plot(R, s_vn_t0_bits, color='black', linestyle=':', linewidth=1.0, alpha=0.6, label=r'$S_{\mathrm{vN}}$ ($T=0$)')

    ax2.axvline(cf_point, color='gray', linestyle=':', alpha=0.7, linewidth=1.5, label='Coulson-Fischer Point')

    ax2.set_ylabel(r'Entropy $S$ (Bits)', fontsize=15)
    ax2.set_ylim(-0.1, 2.2) 
    ax2.set_xlabel(r'Bond Length $R$ ($\mathrm{\AA}$)', fontsize=15)
    ax2.grid(True, linestyle=':', alpha=0.5)
    
    # Panel Label b)
    ax2.text(-0.08, 0.95, 'b)', transform=ax2.transAxes, fontsize=16, fontweight='bold')

    # Legend securely embedded in the bottom right quadrant
    ax2.legend(loc='center right')

    plt.xlim(0.4, 4.0)
    
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\n>> Figure successfully saved to: {plot_path}")

if __name__ == "__main__":
    plot_h2_dissociation_unified()