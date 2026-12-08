"""
Figure 1 (framework and evaluation pipeline) and Figure 2 (IBIP illustration) of the manuscript.
Both are static diagrams; the aspect ratios match the versions placed in the manuscript template.
Usage: python experiments/make_fig1_fig2.py   (writes results/r2/figures/fig1.png and fig2.png)
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'r2', 'figures')
os.makedirs(OUT, exist_ok=True)

# ---------------- Figure 1 ----------------
STEPS = [
    "WDBC (569 × 30), Parkinson's (195 × 22)\nand Cleveland heart disease (303 × 13)",
    "Stratified 80:20 hold-out splits (WDBC) and\n5 × 5-fold CV (subject-grouped for Parkinson's);\nscaling and imputation fitted on training data only",
    "Feature ranking: out-of-fold XGBoost\npermutation importance (training data)",
    "Feature allocation\nSequential | Random |\nImportance-Blocked | IBIP",
    r"Classical projection $\varphi_q = \pi\,\tanh(\mathbf{W}_q^{\top}\mathbf{x}_q/\sqrt{d_q})$;" + "\n" +
    r"encoding $R_y(\varphi_q)\,R_z(e_q)$",
    "Interaction topology\n(2-qubit gates / 3-qubit graphs)",
    r"Variational: $R_y(v_q)\,R_z(v_q)$",
    "Pauli-Z expectations → linear readout\n→ sigmoid; BCE loss, SuperGD",
    "Binary class prediction\n(e.g., benign / malignant)",
]
SHADED = (3, 5)
W_IN, H_IN = 3.6, 3.6 * 1353 / 897          # same aspect ratio as the placed figure
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
ax.set_xlim(0, 10); ax.set_ylim(0, 10 * H_IN / W_IN)
top = 10 * H_IN / W_IN - 0.25
line_h, pad, gap = 0.36, 0.20, 0.36
heights = [pad * 2 + line_h * (s.count('\n') + 1) for s in STEPS]
total = sum(heights) + gap * (len(STEPS) - 1)
y = top - (top - 0.25 - total) / 2              # centre the stack vertically
boxes = []
for i, (s, h) in enumerate(zip(STEPS, heights)):
    y0 = y - h
    ax.add_patch(FancyBboxPatch((0.35, y0), 9.3, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc='#d6e2f3' if i in SHADED else '#eef2f8', ec='#33475b', lw=0.9))
    ax.text(5, y0 + h / 2, s, ha='center', va='center', fontsize=6.4, linespacing=1.35)
    boxes.append((y0, y))
    y = y0 - gap
for (b0, _), (_, t1) in zip(boxes[:-1], boxes[1:]):
    ax.annotate('', xy=(5, t1 + 0.03), xytext=(5, b0 - 0.03),
                arrowprops=dict(arrowstyle='-|>', lw=0.9, color='#33475b', mutation_scale=7,
                                shrinkA=0, shrinkB=0))
fig.savefig(os.path.join(OUT, 'fig1.png'), dpi=600)
plt.close(fig)

# ---------------- Figure 2 ----------------
W2, H2 = 2.1, 2.96                               # same aspect ratio as the placed figure
fig = plt.figure(figsize=(W2, H2))
ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
ax.set_xlim(0, 210); ax.set_ylim(296, 0)
ax.text(105, 14, 'Permutation Importance Ranking', ha='center', va='center', fontsize=6.6)
for r in range(6):
    yy = 55 + r * 40
    ax.text(12, yy, f'Rank {r + 1}', ha='left', va='center', fontsize=6.6)
    ax.annotate('', xy=(132, yy), xytext=(70, yy),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color='black', mutation_scale=6))
    ax.text(178, yy, rf'$\mathrm{{Q}}_{{{r % 3}}}$', ha='center', va='center', fontsize=7.4)
ax.text(12, 288, '…', ha='left', va='center', fontsize=8)
fig.savefig(os.path.join(OUT, 'fig2.png'), dpi=600)
plt.close(fig)
print('written', OUT)
