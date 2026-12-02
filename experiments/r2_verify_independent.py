"""Independent re-computation of the headline statistics directly from runs.jsonl (no shared code with r2_analyze.py)."""
import json, numpy as np
from scipy import stats
R = [json.loads(l) for l in open("results/r2/runs.jsonl")]
def acc(r):
    y = np.array(r["y_test"]); p = (np.array(r["prob_y1"]) >= 0.5).astype(int); return 100 * np.mean(p == y)
def get(split, alloc, top="cnot_star", nq=3):
    c = [r for r in R if r["split"] == split and r["alloc"] == alloc and r["top"] == top and r["nq"] == nq and r["opt"] == "supergd"
         and r["gm"] == "exact" and not r["legacy"] and r["lr"] == 0.01 and r["lam"] == 0.5 and r["init"] is None and r["ranker"] in ("xgboost", "-")]
    assert len(c) == 1, (split, alloc, len(c)); return acc(c[0])
out = {}
for lab, splits in (("5 seeds", [f"wdbc|hold|{s}" for s in (0, 42, 123, 777, 2025)]), ("20 seeds", [f"wdbc|hold|{s}" for s in range(20)])):
    a = np.array([get(s, "ibip") for s in splits]); b = np.array([get(s, "sequential") for s in splits])
    t, p = stats.ttest_rel(a, b); out[lab] = (round(a.mean(), 2), round(b.mean(), 2), round((a - b).mean(), 2), round(p, 3))
cv = [f"wdbc|cv{r}|{k}" for r in range(42, 47) for k in range(1, 6)]
for other in ("sequential", "importance_blocked", "random"):
    d = np.array([get(s, "ibip") - get(s, other) for s in cv])
    t = d.mean() / np.sqrt((1 / 25 + 0.25) * d.var(ddof=1)); p = 2 * stats.t.sf(abs(t), 24)
    out[f"cv ibip-{other}"] = (round(d.mean(), 2), round(p, 3))
d20 = np.array([get(f"wdbc|hold|{s}", "ibip") - get(f"wdbc|hold|{s}", "importance_blocked") for s in range(20)])
out["20 ibip-blocked"] = (round(d20.mean(), 2), round(stats.ttest_1samp(d20, 0).pvalue, 3))
print(json.dumps(out, indent=1))
