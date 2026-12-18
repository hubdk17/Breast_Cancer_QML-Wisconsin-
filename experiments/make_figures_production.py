"""Redraw manuscript Figures 1-6 in the journal's production format (no titles inside images, panel labels
(a), (b), (c), sentence case, italic symbols), from results/r2/runs.jsonl and results/r2/summary.json.
Usage: python experiments/make_figures_production.py"""
import json, os, sys, runpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import r2_analyze as A
from r2_pipeline import CONFIG
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600, "mathtext.fontset": "dejavusans"})
col = {"ibip": "#2a6f97", "sequential": "#c8553d", "importance_blocked": "#8a8a8a", "random": "#6a994e"}
S = json.load(open(os.path.join(A.OUT, "summary.json")))
runs = A.load_runs()
S20 = [f"wdbc|hold|{s}" for s in CONFIG["seeds20"]]
CV = [f"wdbc|cv{r}|{k}" for r in CONFIG["cv_repeats"] for k in range(1, 6)]
by = {a: A.pick(runs, alloc=a) for a in CONFIG["allocations"]}
A.fig_allocations(by, S20, CV, plt, col)
A.fig_topologies(S, plt, col)
A.fig_optimization(S, plt)
A.fig_external(S, plt, col)
runpy.run_path(os.path.join(HERE, "make_fig1_fig2.py"), run_name="__main__")
print("written to", A.FIG)
