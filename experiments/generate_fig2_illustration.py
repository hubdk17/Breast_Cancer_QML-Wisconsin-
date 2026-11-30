import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

def generate_figure2():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial'],
        'font.size': 9,
        'axes.spines.top': False,
        'axes.spines.right': False
    })

    fig = plt.figure(figsize=(7.2, 4.5), dpi=300)
    ax = fig.add_subplot(111)
    ax.axis('off')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # 1. Title / Header: Ranked Feature Vector
    ax.text(50, 96, "Feature Importance Ranking: $\\mathcal{R} = [r_1, r_2, \\dots, r_{30}]$ (Monotonically Decreasing)", 
            ha='center', va='center', fontsize=10, fontweight='bold', color='#1a252f')
    
    # Feature blocks across the top (ranked)
    n_feat = 10
    box_w = 7.5
    start_x = 12.5
    for i in range(n_feat):
        x = start_x + i * 7.8
        color_val = plt.cm.Blues_r(0.2 + 0.7 * (i / n_feat))
        text_label = f"$r_{{{i+1}}}$" if i < 9 else "$r_{30}$"
        box = FancyBboxPatch((x, 84), 6.8, 7.5, boxstyle="round,pad=0.2,rounding_size=0.8",
                             fc=color_val, ec='#2c3e50', lw=1.0)
        ax.add_patch(box)
        text_color = 'white' if i < 5 else 'black'
        ax.text(x + 3.4, 87.75, text_label, ha='center', va='center', fontsize=8.5, fontweight='bold', color=text_color)
    
    ax.text(start_x + 9 * 7.8 - 4.0, 87.75, "...", ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(50, 79.5, "Highest Importance ($I_1$) $\\longrightarrow$ Lowest Importance ($I_{30}$)",
            ha='center', va='center', fontsize=8.5, fontstyle='italic', color='#555')

    # Divider line
    ax.plot([5, 95], [76, 76], color='#bdc3c7', lw=1.0, ls='--')

    # 2. Left Panel: Contiguous / Block Allocation (Register Starvation)
    ax.text(26, 71, "(a) Contiguous / Block Allocation", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#c0392b')
    ax.text(26, 67, "High Information Imbalance: $\\Delta S = \\mathcal{O}(K(I_1 - I_D))$", ha='center', va='center', fontsize=8, color='#7f8c8d')

    # Register boxes left
    reg_colors_contig = ['#2980b9', '#7f8c8d', '#bdc3c7']
    reg_labels = ["Register $Q_0$ (Dominant)", "Register $Q_1$ (Intermediate)", "Register $Q_2$ (Starved)"]
    reg_subtext = ["Features: $r_1 \\dots r_{10}$ (High predictive power)",
                   "Features: $r_{11} \\dots r_{20}$ (Moderate power)",
                   "Features: $r_{21} \\dots r_{30}$ (Near-zero power)"]
    bar_widths = [36, 18, 4]

    for i in range(3):
        y = 57 - i * 14
        # Register card
        card = FancyBboxPatch((5, y-3), 42, 11, boxstyle="round,pad=0.2,rounding_size=1.0",
                              fc='#fdfefe', ec='#bdc3c7', lw=0.8)
        ax.add_patch(card)
        ax.text(7, y+5.5, reg_labels[i], ha='left', va='center', fontsize=8, fontweight='bold', color='#2c3e50')
        ax.text(7, y+2, reg_subtext[i], ha='left', va='center', fontsize=7, color='#555')
        
        # Power bar
        bar_bg = patches.Rectangle((7, y-1.5), 38, 2.5, fc='#ecf0f1', ec='none')
        ax.add_patch(bar_bg)
        bar_fill = patches.Rectangle((7, y-1.5), bar_widths[i], 2.5, fc='#e74c3c' if i==2 else '#3498db', ec='none')
        ax.add_patch(bar_fill)
        if i == 2:
            ax.text(12, y-0.25, "Starvation: $\\nabla_{W_2} \\mathcal{L} \\to 0$", fontsize=6.5, color='#c0392b', fontweight='bold')

    # Vertical divider
    ax.plot([50, 50], [12, 74], color='#bdc3c7', lw=1.2)

    # 3. Right Panel: Importance-Balanced Interleaved Projection (IBIP)
    ax.text(74, 71, "(b) Proposed IBIP (Round-Robin Cyclic)", ha='center', va='center', fontsize=9.5, fontweight='bold', color='#27ae60')
    ax.text(74, 67, "Strictly Bounded Imbalance: $|S_p - S_q| \\leq I_1 - I_D$", ha='center', va='center', fontsize=8, color='#7f8c8d')

    ibip_labels = ["Register $Q_0$ (Balanced)", "Register $Q_1$ (Balanced)", "Register $Q_2$ (Balanced)"]
    ibip_subtext = ["Ranks: $r_1, r_4, r_7, \\dots, r_{28}$",
                    "Ranks: $r_2, r_5, r_8, \\dots, r_{29}$",
                    "Ranks: $r_3, r_6, r_9, \\dots, r_{30}$"]
    ibip_bar_widths = [21, 20, 19]

    for i in range(3):
        y = 57 - i * 14
        # Register card
        card = FancyBboxPatch((53, y-3), 42, 11, boxstyle="round,pad=0.2,rounding_size=1.0",
                              fc='#f4fbf7', ec='#a3e4d7', lw=0.8)
        ax.add_patch(card)
        ax.text(55, y+5.5, ibip_labels[i], ha='left', va='center', fontsize=8, fontweight='bold', color='#1e8449')
        ax.text(55, y+2, ibip_subtext[i], ha='left', va='center', fontsize=7, color='#555')
        
        # Power bar
        bar_bg = patches.Rectangle((55, y-1.5), 38, 2.5, fc='#eaeded', ec='none')
        ax.add_patch(bar_bg)
        bar_fill = patches.Rectangle((55, y-1.5), ibip_bar_widths[i], 2.5, fc='#2ecc71', ec='none')
        ax.add_patch(bar_fill)
        ax.text(77, y-0.25, f"$S_{i} \\approx {ibip_bar_widths[i]*0.05:.2f}$ (Active Gradient)", fontsize=6.5, color='#145a32')

    # Bottom summary footnote box
    footnote_box = FancyBboxPatch((5, 2), 90, 8, boxstyle="round,pad=0.2,rounding_size=0.8",
                                  fc='#f8f9fa', ec='#d5dbdb', lw=0.8)
    ax.add_patch(footnote_box)
    ax.text(50, 6, "Mathematical Guarantee (Propositions 1 & 2): IBIP prevents sub-circuit collapse by ensuring every qubit\nreceives a non-vanishing share of discriminative information, sustaining active gradient updates across all registers.",
            ha='center', va='center', fontsize=7.5, color='#2c3e50')

    plt.tight_layout()
    out_path = 'results/figures/revision/fig2_ibip_illustration.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated high-resolution Figure 2 at {out_path} (300 DPI)")

if __name__ == '__main__':
    generate_figure2()
