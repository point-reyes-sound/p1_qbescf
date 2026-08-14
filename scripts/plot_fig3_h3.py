import numpy as np
import matplotlib.pyplot as plt
import os

def generate_h3_master_plot():
    print(">> Generating Figure 3 (H3 Symmetric Dissociation)...")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    data_path = os.path.join(repo_root, 'data', 'raw', 'fig3_h3_dissociation.npz')
    plot_path = os.path.join(repo_root, 'figures', 'Fig3_H3_Dissociation.png')
    
    if not os.path.exists(data_path):
        print(f"Error: Data not found at {data_path}")
        return
        
    data = np.load(data_path)
    
    R = data['R']
    E_FCI = data['E_FCI']
    E_ROHF = data['E_ROHF']
    E_UHF = data['E_UHF']
    E_UCCSD = data['E_CCSD'] 
    E_QBE_T0 = data['E_QBE_T0']
    F_QBE_T06 = data['F_QBE_T06']
    
    # Mapped to the correct keys saved by fig3_h3.py
    S_config_T0 = data['S_QBE_T0']
    S_vN_T0 = data['S_vN_T0']
    S_vN_T06 = data['S_vN_T06'] 
    Hessian_Eig = data['Hessian_Eig']

    # Set exact FCI minimum as the zero relative energy baseline
    E_ref = np.min(E_FCI)

    # Plot styling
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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10), sharex=True, gridspec_kw={'hspace': 0.1})

    # ==========================================
    # Top Panel: Relative Energy
    # ==========================================
    ax1.plot(R, E_FCI - E_ref, color='#e0e0e0', lw=6, label='FCI')
    ax1.plot(R, E_ROHF - E_ref, color='royalblue', ls='--', lw=2.5, label='ROHF')
    ax1.plot(R, E_UCCSD - E_ref, color='seagreen', ls='-.', lw=2.5, label='CCSD')
    ax1.plot(R, E_UHF - E_ref, color='peru', ls=':', lw=3, label='UHF')
    
    ax1.plot(R, E_QBE_T0 - E_ref, color='black', lw=2, marker='o', mfc='none', 
             markevery=10, label=r'$E_{\mathrm{QBE}} (T=0)$')
             
    ax1.plot(R, F_QBE_T06 - E_ref, color='deeppink', lw=1.2, ls='--', 
             label=r'$F_{\mathrm{QBE}} (T=0.06\ \mathrm{Ha})$')

    ax1.set_ylabel(r'Relative Energy ($E_h$)', fontsize=15)
    ax1.set_ylim(-0.02, 0.45)
    
    handles, labels = ax1.get_legend_handles_labels()
    order = [0, 1, 4, 2, 3, 5]
    ax1.legend([handles[idx] for idx in order], [labels[idx] for idx in order], 
               loc='upper center', ncol=3, frameon=False)
    
    ax1.grid(True, ls=':', alpha=0.6)
    ax1.text(-0.08, 0.95, 'a)', transform=ax1.transAxes, fontsize=16, fontweight='bold')

    # ==========================================
    # Bottom Panel: Phase-Space Topology
    # ==========================================
    ax2.plot(R, S_config_T0, color='rebeccapurple', lw=1.5, label=r'$S_{\mathrm{config}} (T=0)$')
    ax2.plot(R, S_vN_T06, color='gray', ls='-.', lw=2.5, label=r'$S_{\mathrm{vN}} (T=0.06\ \mathrm{E_h})$')
    ax2.plot(R, S_vN_T0, color='gray', ls=':', lw=1.5, label=r'$S_{\mathrm{vN}} (T=0)$')

    ax2.set_xlabel(r'Equilateral Side Length $R$ ($\mathrm{\AA}$)', fontsize=15)
    ax2.set_ylabel(r'Entropy $S$ (Bits)', fontsize=15)
    ax2.set_ylim(-0.2, 3.8)
    ax2.grid(True, ls=':', alpha=0.6)
    
    ax2.text(-0.08, 0.95, 'b)', transform=ax2.transAxes, fontsize=16, fontweight='bold')

    # Secondary Y-Axis (Hessian)
    ax3 = ax2.twinx()
    ax3.plot(R, Hessian_Eig, color='red', lw=1.0, label=r'Hessian $\lambda_0$')
    ax3.set_ylabel(r'$\lambda_{\mathrm{min}}(\mathbf{H}) \rightarrow$', fontsize=15)
    ax3.set_ylim(-0.40, 0.05)
    
    pts_R = [0.68, 1.52, 3.60]
    labels_pts = ['(1)', '(2)', '(3)']
    
    for pt, lbl in zip(pts_R, labels_pts):
        idx = np.argmin(np.abs(R - pt))
        ax2.plot(R[idx], S_config_T0[idx], marker='o', markersize=14, 
                 color='rebeccapurple', mfc='none', mew=2.5)
        ax2.annotate(lbl, (R[idx], S_config_T0[idx] - 0.35), ha='center', 
                     color='rebeccapurple', fontsize=13, fontweight='bold')

    lines_2, labels_2 = ax2.get_legend_handles_labels()
    lines_3, labels_3 = ax3.get_legend_handles_labels()
    ax2.legend(lines_2 + lines_3, labels_2 + labels_3, loc='center right', frameon=False)

    ax1.set_xlim(0.4, 4.0)
    
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    plt.savefig(plot_path, dpi=400, bbox_inches='tight')
    print(f"\n>> Figure successfully saved to: {plot_path}")

if __name__ == "__main__":
    generate_h3_master_plot()