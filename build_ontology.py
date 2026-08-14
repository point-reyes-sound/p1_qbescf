import os

def build_ontology():
    """
    Constructs the repository ontology element by element based on the explicit logic: 
    fig{x}.py -> fig{x}_*.npz -> plot_fig{x}*.py -> Fig{x}_*.png.
    """
    ontology = {}
    
    descriptions = {
        "fig1": "H2 convergence data at equilibrium.",
        "fig2": "H2 Coulson Fischer Point.",
        "fig3": "H3 symmetric stretch at D3h.",
        "fig4": "H3 spatial natural orbitals and their configuration entropy",
        "fig5": "H4 rectangular scan.",
        "fig6": "H4 berry phase loop.",
        "fig7a": "Entropic regularisation of the BeH2 conical intersection",
        "fig7bcd": "Entropic regularisation of the BeH2 conical intersection"
    }

    # ==========================================
    # ELEMENT 1: Convergence
    # ==========================================
    ontology["fig1"] = {
        "generator_script": "scripts/fig1_convergence.py",
        "data_output": "data/fig1_convergence.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig1_convergence.py",
                "figure_output": "figures/Fig1_Convergence.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 2: H2 Dissociation
    # ==========================================
    ontology["fig2"] = {
        "generator_script": "scripts/fig2_h2_dissociation.py",
        "data_output": "data/raw/fig2_h2_dissociation.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig2_h2_dissociation.py",
                "figure_output": "figures/Fig2_H2_Dissociation.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 3: H3 Dissociation
    # ==========================================
    ontology["fig3"] = {
        "generator_script": "scripts/fig3_h3.py",
        "data_output": "data/raw/fig3_h3_dissociation.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig3_h3.py",
                "figure_output": "figures/Fig3_H3_Dissociation.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 4: H3 Spatial Natural Orbitals
    # ==========================================
    ontology["fig4"] = {
        "generator_script": "scripts/fig4_h3_spatial_nos.py",
        "data_output": "data/raw/h3_qbe_spatial_no.npz",
        "plotters": []
    }

    # ==========================================
    # ELEMENT 5: H4 Rectangular Scan
    # ==========================================
    ontology["fig5"] = {
        "generator_script": "scripts/fig5_h4_rectangular_scan.py",
        "data_output": "data/h4_square_scan_631g_final.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig5_h4_rectangular.py",
                "figure_output": "figures/Fig5_H4_Rectangular.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 6: H4 Berry Phase Loop
    # ==========================================
    ontology["fig6"] = {
        "generator_script": "scripts/fig6_h4_berry_phaseloop.py",
        "data_output": "data/fig6_h4_berry_data.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig6_h4_berryloop.py",
                "figure_output": "figures/Fig6_H4_Berry.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 7a: BeH2 Panel A (Energy Topology)
    # ==========================================
    ontology["fig7a"] = {
        "generator_script": "scripts/fig7_panel_a_beh2.py",
        "data_output": "data/fig7a_beh2_data.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig7_composite_beh2.py",
                "figure_output": "figures/Fig7_Composite_BeH2.png"
            }
        ]
    }

    # ==========================================
    # ELEMENT 7bcd: BeH2 Panels B, C, D (Phase Space)
    # ==========================================
    ontology["fig7bcd"] = {
        "generator_script": "scripts/fig7_bcd_beh2.py",
        "data_output": "data/fig7bcd_beh2_data.npz",
        "plotters": [
            {
                "script": "scripts/plot_fig7_composite_beh2.py",
                "figure_output": "figures/Fig7_Composite_BeH2.png"
            }
        ]
    }

    # Output the customer-facing build sequence to the terminal
    print("Building Ontology...\n")
    for key, data in ontology.items():
        element_id = key.replace('fig', '')
        desc = descriptions[key]
        data_out = data["data_output"]
        
        if data["plotters"]:
            plot_script = data["plotters"][0]["script"]
            print(f"Element {element_id} ({desc}) built as data in {data_out} and plotted with {plot_script}.")
        else:
            print(f"Element {element_id} ({desc}) built as data in {data_out}.")
    print("")

    # Write the static, computable markdown
    repo_root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(repo_root, "ONTOLOGY.md"), "w") as f:
        f.write("# Repository Ontology\n\n")
        f.write("Explicit mapping of the QBE-SCF data pipeline.\n\n")
        
        for base_id, data in ontology.items():
            desc = descriptions[base_id]
            f.write(f"### {base_id.upper()}: {desc}\n")
            f.write(f"* **Generator:** `{data['generator_script']}`\n")
            f.write(f"* **Data State:** `{data['data_output']}`\n")
            for plot in data['plotters']:
                f.write(f"  * **Plotting Script:** `{plot['script']}`\n")
                f.write(f"  * **Figure Output:** `{plot['figure_output']}`\n")
            f.write("\n")

if __name__ == "__main__":
    build_ontology()