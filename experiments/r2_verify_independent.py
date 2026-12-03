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

# ---- additions of the final revision ----
def get2(split, alloc, top="cnot_star", nq=3, ranker=None):
    c = [r for r in R if r["split"] == split and r["alloc"] == alloc and r["top"] == top and r["nq"] == nq and r["opt"] == "supergd"
         and r["gm"] == "exact" and not r["legacy"] and r["lr"] == 0.01 and r["lam"] == 0.5 and r["init"] is None
         and r["ranker"] == (ranker or ("xgboost" if alloc in ("ibip", "importance_blocked") else "-"))]
    assert len(c) == 1, (split, alloc, top, len(c)); return acc(c[0])
S20 = [f"wdbc|hold|{s}" for s in range(20)]
ind = {a: np.array([get2(s, a, top="none") for s in S20]) for a in ("ibip", "sequential", "random", "importance_blocked")}
out2 = {f"independent ibip-{a}": (round((ind['ibip'] - ind[a]).mean(), 2), round(stats.ttest_rel(ind['ibip'], ind[a]).pvalue, 3)) for a in ("sequential", "random", "importance_blocked")}
out2["independent ibip mean"] = round(ind["ibip"].mean(), 2)
ps = []
for top in ("cnot_star", "cnot_chain", "full_mesh", "swap_star", "swap_chain", "cnot_ring"):
    a = np.array([get2(s, "ibip", top=top) for s in S20]); ps.append((top, round((a - ind['ibip']).mean(), 2), stats.ttest_rel(a, ind['ibip']).pvalue))
order = sorted(range(len(ps)), key=lambda i: ps[i][2]); run = 0; holm = {}
for k, i in enumerate(order):
    run = max(run, min(1, (len(ps) - k) * ps[i][2])); holm[ps[i][0]] = round(run, 3)
out2["ibip topology vs independent (diff, holm p)"] = {t: (d, holm[t]) for t, d, _ in ps}
g = np.array([get2(s, "ibip", ranker="grouped_rf") for s in S20]); c = np.array([get2(s, "ibip", ranker="conditional_rf") for s in S20])
seq = np.array([get2(s, "sequential") for s in S20])
out2["grouped ibip 20"] = (round(g.mean(), 2), round(stats.ttest_rel(g, seq).pvalue, 3))
out2["conditional ibip 20"] = (round(c.mean(), 2), round(stats.ttest_rel(c, seq).pvalue, 3))
print(json.dumps(out2, indent=1))
