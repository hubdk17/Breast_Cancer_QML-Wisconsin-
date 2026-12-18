"""Redraw manuscript Figures 4, 5 and 6 (fig4_topologies.png, fig6_optimization.png, fig5_external.png) from results/r2/summary.json.
Usage: python experiments/make_fig_topologies_optimization.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r2_analyze
S = json.load(open(os.path.join(r2_analyze.OUT, "summary.json")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
col = {"ibip": "#2a6f97", "sequential": "#c8553d", "importance_blocked": "#8a8a8a", "random": "#6a994e"}
r2_analyze.fig_topologies(S, plt, col)
r2_analyze.fig_optimization(S, plt)
r2_analyze.fig_external(S, plt, col)
print("written to", r2_analyze.FIG)
