#!/bin/bash

# Set default execution level to 1 (Standard User - Plotting only)
LEVEL=${1:-1}

echo "================================================================="
echo "QBE-SCF Data & Visualization Pipeline"
echo "Execution Level: $LEVEL"
echo "================================================================="

if [ "$LEVEL" -eq 2 ]; then
    echo ""
    echo ">>> LEVEL 2: EXECUTING DATA GENERATORS (Solver Dependency Required) <<<"
    echo "Generating FIG1 data..."
    python scripts/fig1_convergence.py
    echo "Generating FIG2 data..."
    python scripts/fig2_h2_dissociation.py
    echo "Generating FIG3 data..."
    python scripts/fig3_h3.py
    echo "Generating FIG4 data..."
    python scripts/fig4_h3_spatial_nos.py
    echo "Generating FIG5 data..."
    python scripts/fig5_h4_rectangular_scan.py
    echo "Generating FIG6 data..."
    python scripts/fig6_h4_berry_phaseloop.py
    echo "Generating FIG7A data..."
    python scripts/fig7_panel_a_beh2.py
    echo "Generating FIG7BCD data..."
    python scripts/fig7_bcd_beh2.py
    echo ">>> DATA GENERATION COMPLETE <<<"
    echo ""
fi

if [ "$LEVEL" -eq 1 ] || [ "$LEVEL" -eq 2 ]; then
    echo ">>> LEVEL 1: EXECUTING PLOTTING SCRIPTS (No Solver Dependency) <<<"
    echo "Rendering FIG1..."
    python scripts/plot_fig1_convergence.py
    echo "Rendering FIG2..."
    python scripts/plot_fig2_h2_dissociation.py
    echo "Rendering FIG3..."
    python scripts/plot_fig3_h3.py
    echo "Rendering FIG5..."
    python scripts/plot_fig5_h4_rectangular.py
    echo "Rendering FIG6..."
    python scripts/plot_fig6_h4_berryloop.py
    echo "Rendering FIG7..."
    python scripts/plot_fig7_composite_beh2.py
    echo ">>> ALL FIGURES RENDERED <<<"
else
    echo "Error: Invalid execution level. Use 1 (default plotting) or 2 (full generation)."
    exit 1
fi

echo "================================================================="
echo "Pipeline Finished."