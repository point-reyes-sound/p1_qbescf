import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import os

# --- Path Setup ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH_A = os.path.join(PROJECT_ROOT, 'data', 'fig7a_beh2_data.npz')
DATA_PATH_BCD = os.path.join(PROJECT_ROOT, 'data', 'fig7bcd_beh2_data.npz')

def make_subtle_cool_cmap():
    colors = [
        (0.0,  "#000000"), 
        (0.2,  "#001144"),
        (0.4,  "#003388"),
        (0.6,  "#0099CC"),
        (0.8,  "#00DD99"),
        (1.0,  "#CCFF00"), 
    ]
    return mcolors.LinearSegmentedColormap.from_list("SubtleCool", colors)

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

def plot_fig7_composite():
    print(">> Rendering Figure 7: 2x2 Composite (BeH2 Conical Intersection in Bohr)...")
    
    if not os.path.exists(DATA_PATH_A) or not os.path.exists(DATA_PATH_BCD):
        print("Error: Required data files not found in the /data directory.")
        return

    # --- Load Panel A Data (Energy) ---
    d_a = np.load(DATA_PATH_A)
    # Convert reaction coordinate to Bohr
    x_bohr_a = d_a['x_ang'] / 0.529177
    E_S0 = d_a['E_S0']
    E_S1 = d_a['E_S1']
    E_T0 = d_a['E_T0']
    E_ref = d_a['E_ref']
    
    T_POINTS_TARGET = [0.0, 0.04, 0.06]
    E_QBE = {T: d_a[f'E_QBE_{T}'] for T in T_POINTS_TARGET}

    # --- Load Panel B, C, D Data (Entropy, Phase-Space, Spatial) ---
    d_bcd = np.load(DATA_PATH_BCD)
    # Convert reaction coordinate to Bohr
    x_bohr_bcd = d_bcd['x_ang'] / 0.529177
    t_map = d_bcd['t']
    S_map = d_bcd['S']
    
    # Coordinates are inherently in Bohr from the PySCF generation grid
    Y_bohr = d_bcd['Y'] 
    Z_bohr = d_bcd['Z'] 
    rho_diff = d_bcd['rho_diff']
    
    q_bohr = d_bcd['q'] 
    k = d_bcd['k']
    W_lb = d_bcd['W_lb']
    captured_T = d_bcd['captured_T']
    
    # Extract precise 1D Entropy Slices
    idx_0 = 0
    idx_04 = np.argmin(np.abs(t_map - 0.04))
    idx_06 = np.argmin(np.abs(t_map - 0.06))
    
    S_0 = S_map[idx_0, :]
    S_04 = S_map[idx_04, :]
    S_06 = S_map[idx_06, :]

    set_pub_style()
    
    # --- Figure Setup (2x2 Grid) ---
    fig = plt.figure(figsize=(12, 10))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1], hspace=0.25, wspace=0.35)
    
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1]) 

    colors = ['k', '#e74c3c', '#8e44ad']
    styles = ['--', '-', '-']
    lws_energy = [2.0, 1.5, 2.5]
    
    # EXACT CONVENTION: Distinguishing Energy (T=0) from Free Energy (T>0)
    labels_energy = [
        r'$E_{\mathrm{QBE}}(T=0)$', 
        r'$F_{\mathrm{QBE}}(T=0.04\ \mathrm{Ha})$', 
        r'$F_{\mathrm{QBE}}(T=0.06\ \mathrm{Ha})$'
    ]

    # =========================================================================
    # PANEL A: Energy Topology (Top Left)
    # =========================================================================
    ax_a.plot(x_bohr_a, E_S0 - E_ref, color='#1f77b4', lw=1.5, label='CAS-CI $S_0$', zorder=1)
    ax_a.plot(x_bohr_a, E_S1 - E_ref, color='#2ca02c', lw=1.5, label='CAS-CI $S_1$', zorder=1)
    ax_a.plot(x_bohr_a, E_T0 - E_ref, color='#ff7f0e', lw=1.5, label='CAS-CI $T_0$', zorder=1)
    
    for T_val, col, sty, lw, lab in zip(T_POINTS_TARGET, colors, styles, lws_energy, labels_energy):
        ax_a.plot(x_bohr_a, E_QBE[T_val] - E_ref, color=col, ls=sty, lw=lw, label=lab, zorder=3)
        
    ax_a.set_ylim(0.0, 0.45)
    ax_a.set_xlabel(r'Reaction Coordinate $x$ ($a_0$)')
    ax_a.set_ylabel(r'Relative Energy (Ha)')
    ax_a.legend(loc='upper left')

    # =========================================================================
    # PANEL B: 1D Configurational Entropy (Bottom Left)
    # =========================================================================
    lws_entropy = [1.5, 1.2, 1.5] 
    
    ax_b.plot(x_bohr_bcd, S_0, color=colors[0], ls=styles[0], lw=lws_entropy[0], label=r'$S(T=0)$', zorder=3)
    ax_b.plot(x_bohr_bcd, S_04, color=colors[1], ls=styles[1], lw=lws_entropy[1], label=r'$S(T=0.04)$', zorder=3)
    ax_b.plot(x_bohr_bcd, S_06, color=colors[2], ls=styles[2], lw=lws_entropy[2], label=r'$S(T=0.06)$', zorder=3)
    
    ax_b.set_ylim(-0.1, 2.6)
    ax_b.set_ylabel(r'$S_{\mathrm{conf}}$ (bits)')
    ax_b.set_xlabel(r'Reaction Coordinate $x$ ($a_0$)')
    
    # Legend dropped slightly to avoid intersecting the entropy spike
    ax_b.legend(loc='center left', bbox_to_anchor=(0.02, 0.55), frameon=False)
    
    # Standardize Macroscopic X-Axes (Bohr Limits)
    for ax in [ax_a, ax_b]:
        ax.set_xlim(0.75, 3.8)
        ax.set_xticks([1.0, 2.0, 3.0])
        # Conical Intersections in Bohr
        ax.axvline(2.600, color='gray', linestyle=':', alpha=0.5, zorder=0)
        ax.axvline(2.902, color='gray', linestyle=':', alpha=0.5, zorder=0)

    # =========================================================================
    # PANEL D: Wigner Phase-Space Distribution (Top Right)
    # =========================================================================
    cool_cmap = make_subtle_cool_cmap()
    extent_w = [q_bohr.min(), q_bohr.max(), k.min(), k.max()]
    
    im_d = ax_d.imshow(W_lb.T, origin='lower', aspect='auto', extent=extent_w, cmap=cool_cmap, 
                       vmin=-6.0, vmax=7.0, interpolation='bicubic')
    
    ax_d.set_ylim(-5.0, 5.0)
    ax_d.set_xlabel(r'Transverse Position $y$ ($a_0$)')
    ax_d.set_ylabel(r'Momentum $k_y$ (a.u.)')
    
    ax_d.text(0.95, 0.93, f'$T = {float(captured_T):.2f}$ Ha', color='white', 
              fontweight='bold', ha='right', va='top', transform=ax_d.transAxes)
    
    cb_d = fig.colorbar(im_d, ax=ax_d, pad=0.03, extend='neither')
    cb_d.set_label(r'$W(y,k_y)$', rotation=270, labelpad=20)
    cb_d.set_ticks([-6, -3, 0, 3, 6])

    # =========================================================================
    # PANEL C: Charge Density Difference (Bottom Right)
    # =========================================================================
    rho_diff_scaled = rho_diff * 1000.0
    vmax = np.ceil(np.max(np.abs(rho_diff_scaled)) * 0.8)
    
    im_c = ax_c.contourf(Y_bohr, Z_bohr, rho_diff_scaled, levels=100, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    
    ax_c.set_ylim(-2.0, 2.0)
    ax_c.set_xlabel(r'Transverse Position $y$ ($a_0$)')
    ax_c.set_ylabel(r'$z$ ($a_0$)')
    
    # Position atomic labels in exact Bohr geometry
    ci_y_bohr = 2.540 - 0.46 * 2.6
    ax_c.text(0.0, 0.0, 'Be', fontweight='bold', ha='center', va='center', fontsize=12)
    ax_c.text(ci_y_bohr, 0.0, 'H', color='white', fontweight='bold', ha='center', va='center', fontsize=12)
    ax_c.text(-ci_y_bohr, 0.0, 'H', color='white', fontweight='bold', ha='center', va='center', fontsize=12)
    
    cb_c = fig.colorbar(im_c, ax=ax_c, pad=0.03)
    cb_c.set_label(r'$\Delta \rho = \rho_{\mathrm{QBE}} - \rho_{\mathrm{RHF}}$ ($\times 10^{-3}$)', rotation=270, labelpad=20)
    cb_c.locator = ticker.MaxNLocator(nbins=6)
    cb_c.update_ticks()
    cb_c.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    
    # Standardize Microscopic X-Axes (Bohr Limits)
    for ax in [ax_d, ax_c]:
        ax.set_xlim(-3.0, 3.0)
        ax.set_xticks([-2.0, 0.0, 2.0])
    
    # --- Final Layout & Labeling ---
    for ax, letter in zip([ax_a, ax_d, ax_c, ax_b], ['(a)', '(d)', '(c)', '(b)']):
        ax.text(-0.12, 0.98, letter, transform=ax.transAxes, fontsize=16, fontweight='bold', va='top', ha='right')
        
    for ax in [ax_a, ax_b, ax_c, ax_d]:
        ax.tick_params(axis='both', direction='in', top=True, right=True)
        
    # --- Save Figure ---
    fig_dir = os.path.join(PROJECT_ROOT, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, 'Fig7_Composite_BeH2.pdf')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    print(f">> Master Figure successfully saved to {save_path}")

if __name__ == "__main__":
    plot_fig7_composite()