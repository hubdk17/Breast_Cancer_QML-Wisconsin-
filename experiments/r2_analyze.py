"""
Builds every R2 table, statistic and figure from results/r2/runs.jsonl,
results/r2/classical.jsonl, results/r2/rankings_cache.json and results/r2/extras.json.
Outputs: results/r2/summary.json (all numbers quoted in the manuscript),
results/r2/tables/*.csv and results/r2/figures/*.png.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from r2_pipeline import CACHE_PATH, CLASSICAL_PATH, CONFIG, OUT, RUNS_PATH, build_splits, prepare

TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

ALLOC_NAME = {"ibip": "IBIP", "sequential": "Sequential", "importance_blocked": "Importance-blocked",
              "random": "Random"}
TOP_NAME = {"cnot_star": "CNOT-Star", "cnot_chain": "CNOT-Chain", "cnot_ring": "CNOT-Ring",
            "full_mesh": "Full-Mesh", "swap_star": "SWAP-Star", "swap_chain": "SWAP-Chain",
            "none": "Independent", "swap": "SWAP", "sqrtswap": "√SWAP", "iswap": "iSWAP",
            "cnot01": "CNOT"}
FEATS = None


# --------------------------------------------------------------------------- loading
def load_runs():
    recs = {}
    with open(RUNS_PATH) as f:
        for line in f:
            r = json.loads(line)
            recs[r["id"]] = r          # last write wins (resumed runs)
    return list(recs.values())


def load_classical():
    if not os.path.exists(CLASSICAL_PATH):
        return []
    with open(CLASSICAL_PATH) as f:
        return [json.loads(l) for l in f]


def default(r):
    """Run uses the default training configuration."""
    return (r["opt"] == "supergd" and r["gm"] == "exact" and not r["legacy"] and r["lr"] == CONFIG["lr"]
            and r["lam"] == CONFIG["lam"] and r["init"] is None)


def pick(runs, split_prefix=None, splits=None, nq=3, top="cnot_star", alloc=None, ranker=None, dflt=True, **kw):
    out = []
    for r in runs:
        if split_prefix and not r["split"].startswith(split_prefix):
            continue
        if splits is not None and r["split"] not in splits:
            continue
        if r["nq"] != nq or r["top"] != top or (alloc and r["alloc"] != alloc):
            continue
        if ranker and r["ranker"] != ranker:
            continue
        if alloc in ("ibip", "importance_blocked") and ranker is None and r["ranker"] != "xgboost":
            continue
        if dflt and not default(r):
            continue
        if any(r[k] != v for k, v in kw.items()):
            continue
        out.append(r)
    return {r["split"]: r for r in out}


# --------------------------------------------------------------------------- statistics
def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    sd = d.std(ddof=1)
    if sd > 1e-12:
        tcrit = stats.t.ppf(0.975, n - 1)
        ci = (d.mean() - tcrit * sd / np.sqrt(n), d.mean() + tcrit * sd / np.sqrt(n))
        t, p = stats.ttest_rel(a, b)
        dz = d.mean() / sd
    else:
        ci, t, p, dz = (d.mean(), d.mean()), 0.0, 1.0, 0.0
    try:
        pw = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        pw = 1.0
    return {"n": n, "mean_a": a.mean(), "sd_a": a.std(ddof=1), "mean_b": b.mean(), "sd_b": b.std(ddof=1),
            "diff": d.mean(), "ci_lo": ci[0], "ci_hi": ci[1], "t": float(t), "p_t": float(p),
            "p_wilcoxon": float(pw), "d_z": float(dz), "wins_a": int((d > 0).sum()), "wins_b": int((d < 0).sum()),
            "ties": int((d == 0).sum())}


def corrected_resampled_t(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV."""
    d = np.asarray(diffs, float)
    J = len(d)
    var = d.var(ddof=1)
    if var < 1e-12:
        return {"t": 0.0, "p": 1.0, "J": J, "ci_lo": float(d.mean()), "ci_hi": float(d.mean())}
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    t = d.mean() / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(0.975, J - 1) * se
    return {"t": float(t), "p": float(p), "J": J, "ci_lo": float(d.mean() - h), "ci_hi": float(d.mean() + h)}


def mcnemar_exact(correct_a, correct_b):
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n = a_only + b_only
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(a_only, b_only), n, 0.5))
    return {"a_only": a_only, "b_only": b_only, "p": float(p)}


def m(r, key):
    return r["metrics"][key]


def ms(vals, nd=2):
    vals = np.asarray(vals, float)
    return f"{vals.mean():.{nd}f} ± {vals.std(ddof=1):.{nd}f}"


def oof(runs_by_split, rep, n):
    """Pooled out-of-fold P(y=1) and labels for one CV repetition."""
    prob = np.full(n, np.nan)
    y = np.full(n, -1)
    for k in range(1, CONFIG["n_folds"] + 1):
        r = runs_by_split.get(f"wdbc|cv{rep}|{k}")
        if r is None:
            return None, None
        prob[r["test_index"]] = r["prob_y1"]
        y[r["test_index"]] = r["y_test"]
    return prob, y


def fmtp(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# --------------------------------------------------------------------------- main analysis
def main():
    global FEATS
    runs = load_runs()
    classical = load_classical()
    S = {}
    splits = build_splits()
    from src.dataset import load_biomedical_dataset
    Xw, yw, FEATS = load_biomedical_dataset("wdbc")
    N = len(yw)
    S5 = [f"wdbc|hold|{s}" for s in CONFIG["seeds5"]]
    S20 = [f"wdbc|hold|{s}" for s in CONFIG["seeds20"]]
    REPS = CONFIG["cv_repeats"]
    CV = [f"wdbc|cv{r}|{k}" for r in REPS for k in range(1, 6)]
    CV42 = [f"wdbc|cv{REPS[0]}|{k}" for k in range(1, 6)]
    by = {a: pick(runs, alloc=a) for a in CONFIG["allocations"]}

    def have(a, ss):
        return all(s in by[a] for s in ss)

    # ---------------- Table 3: IBIP vs sequential under three protocols
    rows, t3 = [], {}
    for label, ss in (("5 seeds (hold-out)", S5), ("20 seeds (hold-out)", S20), ("5 × 5-fold CV", CV)):
        if not (have("ibip", ss) and have("sequential", ss)):
            continue
        res = {}
        for metric in ("accuracy", "sensitivity", "specificity", "roc_auc"):
            a = [m(by["ibip"][s], metric) for s in ss]
            b = [m(by["sequential"][s], metric) for s in ss]
            res[metric] = paired(a, b)
        if "CV" in label:
            d = [m(by["ibip"][s], "accuracy") - m(by["sequential"][s], "accuracy") for s in ss]
            res["corrected_t"] = corrected_resampled_t(d, n_train=N * 0.8, n_test=N * 0.2)
            da = [m(by["ibip"][s], "roc_auc") - m(by["sequential"][s], "roc_auc") for s in ss]
            res["corrected_t_auc"] = corrected_resampled_t(da, n_train=N * 0.8, n_test=N * 0.2)
        t3[label] = res
        A = res["accuracy"]
        p_main = res["corrected_t"]["p"] if "CV" in label else A["p_t"]
        cl_, ch_ = (res["corrected_t"]["ci_lo"], res["corrected_t"]["ci_hi"]) if "CV" in label else (A["ci_lo"], A["ci_hi"])
        rows.append([label, f"{A['mean_a']:.2f} ± {A['sd_a']:.2f}", f"{A['mean_b']:.2f} ± {A['sd_b']:.2f}",
                     f"{A['diff']:+.2f} [{cl_:+.2f}, {ch_:+.2f}]", fmtp(p_main), "—" if "CV" in label else fmtp(A["p_wilcoxon"]),
                     f"{A['d_z']:+.2f}", f"{res['roc_auc']['mean_a']:.4f} / {res['roc_auc']['mean_b']:.4f}",
                     fmtp(res["corrected_t_auc"]["p"] if "CV" in label else res["roc_auc"]["p_t"])])
    pd.DataFrame(rows, columns=["Protocol", "IBIP acc (%)", "Sequential acc (%)", "Diff [95% CI]", "p (t)",
                                "p (Wilcoxon)", "d_z", "AUC IBIP / Seq", "p (AUC)"]).to_csv(
        os.path.join(TAB, "T3_ibip_vs_sequential.csv"), index=False)
    S["table3"] = t3

    # pooled out-of-fold comparison per CV repetition (paired, sample level)
    oofres = {}
    for rep in REPS:
        P = {}
        for a in CONFIG["allocations"]:
            pr, yy = oof(by[a], rep, N)
            if pr is None:
                break
            P[a] = pr
        else:
            pos = (yy == 0)                            # malignant positive
            corr = {a: ((P[a] >= 0.5).astype(int) == yy) for a in P}
            brier = {a: ((1 - P[a]) - pos) ** 2 for a in P}
            rec = {"acc": {a: float(corr[a].mean() * 100) for a in P},
                   "sens": {a: float(corr[a][pos].mean() * 100) for a in P},
                   "spec": {a: float(corr[a][~pos].mean() * 100) for a in P},
                   "errors": {a: int((~corr[a]).sum()) for a in P},
                   "brier": {a: float(brier[a].mean()) for a in P}}
            for other in ("sequential", "importance_blocked", "random"):
                rec[f"mcnemar_ibip_vs_{other}"] = mcnemar_exact(corr["ibip"], corr[other])
                rec[f"brier_wilcoxon_ibip_vs_{other}"] = float(stats.wilcoxon(brier["ibip"], brier[other]).pvalue)
            rec["mcnemar_seq_vs_blocked"] = mcnemar_exact(corr["sequential"], corr["importance_blocked"])
            oofres[rep] = rec
    S["oof"] = oofres

    # ---------------- Table 4: four-way ablation (20 seeds + 5x5 CV)
    rows, t4 = [], {}
    for a in CONFIG["allocations"]:
        if not have(a, S20):
            continue
        acc20 = [m(by[a][s], "accuracy") for s in S20]
        row = [ALLOC_NAME[a], ms(acc20), ms([m(by[a][s], "sensitivity") for s in S20]),
               ms([m(by[a][s], "specificity") for s in S20]), f"{np.mean([m(by[a][s], 'roc_auc') for s in S20]):.4f}"]
        entry = {"acc20": float(np.mean(acc20)), "sd20": float(np.std(acc20, ddof=1))}
        if have(a, CV):
            acc_cv = [m(by[a][s], "accuracy") for s in CV]
            row.append(ms(acc_cv))
            entry["acc_cv"] = float(np.mean(acc_cv))
        if a != "ibip" and have("ibip", S20):
            pr = paired([m(by["ibip"][s], "accuracy") for s in S20], acc20)
            entry["vs_ibip_20"] = pr
            row.append(f"{pr['diff']:+.2f} (p = {fmtp(pr['p_t'])})")
            if have(a, CV) and have("ibip", CV):
                d = [m(by["ibip"][s], "accuracy") - m(by[a][s], "accuracy") for s in CV]
                ct = corrected_resampled_t(d, N * 0.8, N * 0.2)
                entry["vs_ibip_cv"] = {"diff": float(np.mean(d)), **ct}
                row.append(f"{np.mean(d):+.2f} (p = {fmtp(ct['p'])})")
        else:
            row += ["—", "—"]
        t4[a] = entry
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "T4_four_way.csv"), index=False, header=False)
    S["table4"] = t4



    # ---------------- four-way allocation with the Independent circuit (E14), 20 seeds
    t4i = {}
    hI = {a: pick(runs, top="none", alloc=a) for a in CONFIG["allocations"]}
    if all(all(s_ in hI[a] for s_ in S20) for a in hI):
        for a in CONFIG["allocations"]:
            acc = [m(hI[a][s_], "accuracy") for s_ in S20]
            t4i[a] = {"acc20": float(np.mean(acc)), "sd20": float(np.std(acc, ddof=1)),
                      "auc20": float(np.mean([m(hI[a][s_], "roc_auc") for s_ in S20]))}
            if a != "ibip":
                pr = paired([m(hI["ibip"][s_], "accuracy") for s_ in S20], acc)
                t4i[a]["vs_ibip_20"] = pr
    S["table4_independent"] = t4i

    # ---------------- block informativeness (link between Propositions and accuracy)
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from src.ranking import get_feature_allocation
    blk = {a: {"min": [], "mean": [], "max": []} for a in CONFIG["allocations"]}
    for s in CONFIG["seeds20"]:
        sid = f"wdbc|hold|{s}"
        r_ibip = by["ibip"].get(sid)
        if r_ibip is None:
            continue
        Xtr, Xte, ytr, yte = prepare(splits[sid])
        ranked = np.array(json.load(open(CACHE_PATH))[r_ibip["ranking_key"]]["ranked"]) if r_ibip.get("ranking_key") else None
        for a in CONFIG["allocations"]:
            alloc = get_feature_allocation(30, 3, a, ranked_indices=ranked, seed=s)
            aucs = []
            for idx in alloc:
                lr_ = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr[:, idx], ytr)
                aucs.append(roc_auc_score(yte, lr_.decision_function(Xte[:, idx])))
            blk[a]["min"].append(min(aucs)); blk[a]["mean"].append(np.mean(aucs)); blk[a]["max"].append(max(aucs))
    S["block_signal"] = {a: {k: float(np.mean(v)) for k, v in d.items()} for a, d in blk.items() if d["min"]}
    if S["block_signal"]:
        acc_vs_min = [(S["block_signal"][a]["min"], S["table4"][a]["acc20"]) for a in S["block_signal"] if a in S["table4"]]
        S["block_signal_note"] = acc_vs_min

    # ---------------- Tables 5/6: topologies (20 hold-out seeds; Holm-adjusted p-values)
    def holm(ps):
        ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
        for i, k in enumerate(o):
            run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
        return adj
    for nq, tops, name in ((2, CONFIG["topologies_2q"], "T5_two_qubit"), (3, CONFIG["topologies_3q"], "T6_three_qubit")):
        tt = {}
        H = {(top, a): pick(runs, nq=nq, top=top, alloc=a) for top in tops for a in ("ibip", "sequential")}
        SS = S20 if all(all(s in H[k] for s in S20) for k in H) else S5
        for top in tops:
            ent = {}
            for a in ("ibip", "sequential"):
                h = H[(top, a)]
                acc = [m(h[s], "accuracy") for s in SS]
                ent[a] = {"acc": float(np.mean(acc)), "sd": float(np.std(acc, ddof=1)), "n": len(SS),
                          "auc": float(np.mean([m(h[s], "roc_auc") for s in SS]))}
                if all(s in h for s in CV42):
                    ent[a]["cv"] = float(np.mean([m(h[s], "accuracy") for s in CV42]))
            pr = paired([m(H[(top, "ibip")][s], "accuracy") for s in SS], [m(H[(top, "sequential")][s], "accuracy") for s in SS])
            ent["diff"], ent["p"] = pr["diff"], pr["p_t"]
            tt[top] = ent
        adj = holm([tt[t]["p"] for t in tops])
        for t, pa in zip(tops, adj):
            tt[t]["p_holm"] = float(pa)
        for a in ("ibip", "sequential"):
            others = [t for t in tops if t != "none"]
            ps = []
            for top in others:
                pr = paired([m(H[(top, a)][s], "accuracy") for s in SS], [m(H[("none", a)][s], "accuracy") for s in SS])
                tt[top][a]["vs_none"] = {"diff": pr["diff"], "p": pr["p_t"]}
                ps.append(pr["p_t"])
            for top, pa in zip(others, holm(ps)):
                tt[top][a]["vs_none"]["p_holm"] = float(pa)
        S[name] = tt
        S[name + "_nseeds"] = len(SS)

    # ---------------- Table 7: classical baselines vs QIVC (5 seeds + CV42)
    cl = defaultdict(dict)
    for c in classical:
        cl[c["model"]][c["split"]] = c
    rows, t7 = [], {}
    models = [("QIVC 3-qubit, sequential", by["sequential"]), ("QIVC 3-qubit, IBIP", by["ibip"]),
              ("QIVC 3-qubit Independent, IBIP", pick(runs, top="none", alloc="ibip")),
              ("QIVC 3-qubit Independent, sequential", pick(runs, top="none", alloc="sequential"))]
    models += [(k, v) for k, v in cl.items()]
    for name, h in models:
        if not all(s in h for s in S5):
            continue
        g = lambda k, ss=S5: [h[s]["metrics"][k] for s in ss]
        ent = {k: float(np.mean(g(k))) for k in ("accuracy", "sensitivity", "specificity", "f1", "roc_auc", "brier")}
        ent["sd_acc"] = float(np.std(g("accuracy"), ddof=1))
        a20_ = [h[s]["metrics"]["accuracy"] for s in S20 if s in h]
        ent["acc20"] = float(np.mean(a20_)) if len(a20_) == 20 else None
        ent["sd20"] = float(np.std(a20_, ddof=1)) if len(a20_) == 20 else None
        cvacc = [h[s]["metrics"]["accuracy"] for s in CV42 if s in h]
        ent["cv"] = float(np.mean(cvacc)) if len(cvacc) == 5 else None
        t7[name] = ent
        rows.append([name, ms(g("accuracy")), ms(g("sensitivity")), ms(g("specificity")), f"{ent['f1']:.2f}",
                     f"{ent['roc_auc']:.4f}", f"{ent['brier']:.4f}", f"{ent['cv']:.2f}" if ent["cv"] else "—"])
    pd.DataFrame(rows, columns=["Model", "Accuracy", "Sensitivity", "Specificity", "F1", "AUC", "Brier", "CV acc"]).to_csv(
        os.path.join(TAB, "T7_classical.csv"), index=False)
    S["table7"] = t7

    # ---------------- Table 8: pooled confusion matrices (5 seeds) and Table 9: thresholds
    rows, t8, t9 = [], {}, {}
    for name, h in models:
        if not all(s in h for s in S5):
            continue
        cm = {k: sum(h[s]["metrics"]["confusion_matrix"][k] for s in S5) for k in ("TP", "FN", "FP", "TN")}
        t8[name] = cm
        rows.append([name, cm["TP"], cm["FN"], cm["FP"], cm["TN"]])
        thr = {}
        for tau in (0.5, 0.4, 0.3, 0.2):
            sens, spec, miss = [], [], []
            for s in S5:
                y = np.asarray(h[s]["y_test"])
                score = 1 - np.asarray(h[s]["prob_y1"])        # malignancy score
                predm = score >= tau
                pos = y == 0
                sens.append(predm[pos].mean() * 100)
                spec.append((~predm[~pos]).mean() * 100)
                miss.append((~predm[pos]).sum())
            thr[tau] = {"sens": float(np.mean(sens)), "spec": float(np.mean(spec)), "missed": float(np.mean(miss))}
        t9[name] = thr
    pd.DataFrame(rows, columns=["Model", "TP", "FN", "FP", "TN"]).to_csv(os.path.join(TAB, "T8_confusion.csv"), index=False)
    S["table8"], S["table9"] = t8, t9

    # ---------------- Table 10: ranking stability and alternative importance measures
    cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}
    rk_by = defaultdict(list)
    for s in CONFIG["seeds20"]:
        Xtr, Xte, ytr, yte = prepare(splits[f"wdbc|hold|{s}"])
        from r2_pipeline import rank_key
        for meth in ["xgboost"] + CONFIG["alt_rankers"] + ["grouped_rf", "conditional_rf"]:
            k = rank_key(Xtr, ytr, meth, s)
            if k in cache:
                rk_by[meth].append(cache[k]["ranked"])
    fixed = []
    Xtr, Xte, ytr, yte = prepare(splits["wdbc|hold|42"])
    for rs in range(100, 110):
        k = rank_key(Xtr, ytr, "xgboost", rs)
        if k in cache:
            fixed.append(cache[k]["ranked"])
    from src.ranking import evaluate_ranking_stability
    t10 = {}
    rows = []
    for meth in ["xgboost"] + CONFIG["alt_rankers"] + ["grouped_rf", "conditional_rf"]:
        if len(rk_by[meth]) < 2:
            continue
        st = evaluate_ranking_stability(rk_by[meth], top_k=10)
        ent = {"rho": st["mean_spearman_rho"], "jacc10": st["mean_topk_jaccard"],
               "top10_freq": {FEATS[int(f)]: v for f, v in st["topk_frequencies"].items()},
               "mean_rank": {FEATS[int(f)]: v for f, v in st["mean_ranks"].items()}}
        # IBIP partitions across splits: how often does a feature land on the same qubit as before?
        hi = pick(runs, alloc="ibip", ranker=meth)
        if all(s in hi for s in S5):
            acc = [m(hi[s], "accuracy") for s in S5]
            ent["ibip_acc5"] = float(np.mean(acc))
            ent["ibip_sd5"] = float(np.std(acc, ddof=1))
            ent["ibip_auc5"] = float(np.mean([m(hi[s], "roc_auc") for s in S5]))
        t10[meth] = ent
        rows.append([meth, f"{ent['rho']:.3f}", f"{ent['jacc10']:.3f}",
                     f"{ent.get('ibip_acc5', np.nan):.2f} ± {ent.get('ibip_sd5', np.nan):.2f}",
                     f"{ent.get('ibip_auc5', np.nan):.4f}"])
    if len(fixed) >= 2:
        st = evaluate_ranking_stability(fixed, top_k=10)
        t10["xgboost_fixed_split_rng"] = {"rho": st["mean_spearman_rho"], "jacc10": st["mean_topk_jaccard"]}
        # determinism: cached rankings were recomputed and verified by `rankings --verify`
    pd.DataFrame(rows, columns=["Ranker", "Spearman rho (20 splits)", "Top-10 Jaccard", "IBIP acc 5 seeds", "IBIP AUC"]).to_csv(
        os.path.join(TAB, "T10_ranking.csv"), index=False)
    S["table10"] = t10


    # ---------------- grouped / conditional importance (E10): 20 seeds + 5x5 CV, paired
    e10 = {}
    gi = pick(runs, alloc="ibip", ranker="grouped_rf")
    gb = pick(runs, alloc="importance_blocked", ranker="grouped_rf")
    ci_ = pick(runs, alloc="ibip", ranker="conditional_rf")
    comps = {"grouped_ibip": gi, "grouped_blocked": gb, "conditional_ibip": ci_}
    for nm, h in comps.items():
        for lab, ss in (("20", S20), ("cv", CV)):
            if all(s in h for s in ss):
                e10[f"{nm}|{lab}"] = {"acc": float(np.mean([m(h[s], "accuracy") for s in ss])),
                                     "sd": float(np.std([m(h[s], "accuracy") for s in ss], ddof=1)),
                                     "auc": float(np.mean([m(h[s], "roc_auc") for s in ss]))}
    pairs = [("grouped_ibip", gi, "default_ibip", by["ibip"]), ("grouped_ibip", gi, "sequential", by["sequential"]),
             ("grouped_ibip", gi, "grouped_blocked", gb), ("conditional_ibip", ci_, "default_ibip", by["ibip"]),
             ("conditional_ibip", ci_, "sequential", by["sequential"])]
    for an, ha, bn, hb in pairs:
        if all(s in ha for s in S20) and all(s in hb for s in S20):
            pr = paired([m(ha[s], "accuracy") for s in S20], [m(hb[s], "accuracy") for s in S20])
            e10[f"{an}_vs_{bn}|20"] = {"diff": pr["diff"], "p": pr["p_t"], "ci_lo": pr["ci_lo"], "ci_hi": pr["ci_hi"]}
        if all(s in ha for s in CV) and all(s in hb for s in CV):
            d = [m(ha[s], "accuracy") - m(hb[s], "accuracy") for s in CV]
            e10[f"{an}_vs_{bn}|cv"] = {"diff": float(np.mean(d)), **corrected_resampled_t(d, N * 0.8, N * 0.2)}
    # stability of the correlation clusters across the 20 training splits
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import adjusted_rand_score
    labs = []
    for s_ in CONFIG["seeds20"]:
        Xtr, _, _, _ = prepare(splits[f"wdbc|hold|{s_}"])
        rho = np.abs(stats.spearmanr(Xtr).correlation)
        dist = np.clip(1 - rho, 0, None); np.fill_diagonal(dist, 0)
        labs.append(fcluster(linkage(squareform(dist, checks=False), "average"), t=0.2, criterion="distance"))
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(20) for j in range(i + 1, 20)]
    e10["clusters"] = {"n_clusters_min": int(min(len(set(l)) for l in labs)), "n_clusters_max": int(max(len(set(l)) for l in labs)),
                       "mean_ari": float(np.mean(aris)), "min_ari": float(np.min(aris))}
    S["e10"] = e10

    # ---------------- Table 11: optimizers, initialisation, sweep
    t11 = {}
    for a in ("sequential", "ibip"):
        for lab, kw in (("SuperGD (exact, default)", dict(opt="supergd", gm="exact", legacy=False)),
                        ("SuperGD (R1 rule)", dict(opt="supergd", gm="approx", legacy=True)),
                        ("SGD", dict(opt="sgd", gm="exact", legacy=False)),
                        ("Adam", dict(opt="adam", gm="exact", legacy=False))):
            h = pick(runs, splits=S5, alloc=a, dflt=False, init=None, lr=CONFIG["lr"], lam=CONFIG["lam"], **kw)
            if len(h) < 5:
                continue
            acc = [m(h[s], "accuracy") for s in S5]
            tl = np.array([h[s]["train_loss"] for s in S5])
            ent = {"acc": float(np.mean(acc)), "sd": float(np.std(acc, ddof=1)),
                   "auc": float(np.mean([m(h[s], "roc_auc") for s in S5])),
                   "final_train_loss": float(tl[:, -1].mean()),
                   "epochs_to_95pct_loss_drop": float(np.mean([np.argmax(l <= l[-1] + 0.05 * (l[0] - l[-1])) + 1 for l in tl])),
                   "fit_seconds": float(np.mean([h[s]["fit_seconds"] for s in S5])),
                   "train_loss_curve": tl.mean(0).tolist(), "train_loss_sd": tl.std(0, ddof=1).tolist()}
            va = [h[s]["val_acc"] for s in S5 if h[s]["val_acc"]]
            if len(va) == 5:
                ent["test_acc_curve"] = np.mean(va, 0).tolist()
            t11[f"{a}|{lab}"] = ent
    init = {}
    for o in ("supergd", "adam", "sgd"):
        h = [r for r in runs if r["split"] == "wdbc|hold|42" and r["alloc"] == "sequential" and r["opt"] == o
             and r["init"] is not None and r["top"] == "cnot_star" and r["nq"] == 3]
        if len(h) >= 2:
            acc = [m(r, "accuracy") for r in h]
            init[o] = {"n": len(h), "acc": float(np.mean(acc)), "sd": float(np.std(acc, ddof=1)),
                       "min": float(np.min(acc)), "max": float(np.max(acc)),
                       "auc": float(np.mean([m(r, "roc_auc") for r in h]))}
    sweeps = {}
    for a in ("sequential", "ibip"):
        sweep = {}
        for lr in CONFIG["sweep_lr"]:
            for lam in CONFIG["sweep_lam"]:
                h = pick(runs, splits=S5, alloc=a, dflt=False, opt="supergd", gm="exact", legacy=False,
                         init=None, lr=lr, lam=lam)
                if a == "ibip":
                    h = {k: v for k, v in h.items() if v["ranker"] == "xgboost"}
                if len(h) == 5:
                    acc = [m(h[s], "accuracy") for s in S5]
                    sweep[f"{lr}|{lam}"] = {"acc": float(np.mean(acc)), "sd": float(np.std(acc, ddof=1)),
                                            "auc": float(np.mean([m(h[s], "roc_auc") for s in S5]))}
        sweeps[a] = sweep
    S["table11"] = {"optimizers": t11, "init": init, "sweep": sweeps["sequential"], "sweep_ibip": sweeps["ibip"]}

    # ---------------- Table 12: external datasets
    t12 = {}
    for ds in ("parkinsons", "heart_disease"):
        _, yd, _ = load_biomedical_dataset(ds)
        nd = len(yd)
        ss = [f"{ds}|cv{r}|{k}" for r in REPS for k in range(1, 6)]
        ent = {}
        for a in CONFIG["allocations"]:
            h = pick(runs, alloc=a, split_prefix=ds)
            if not all(s in h for s in ss):
                continue
            ent[a] = {k: [m(h[s], k) for s in ss] for k in ("accuracy", "sensitivity", "specificity", "roc_auc")}
        for a in CONFIG["allocations"]:
            h = pick(runs, alloc=a, split_prefix=ds, top="none")
            if all(s in h for s in ss):
                ent[f"{a}|none"] = {k: [m(h[s], k) for s in ss] for k in ("accuracy", "sensitivity", "specificity", "roc_auc")}
        for name in ("SVM (RBF)", "Logistic Regression"):
            if name in cl and all(s in cl[name] for s in ss):
                ent[name] = {k: [cl[name][s]["metrics"][k] for s in ss] for k in ("accuracy", "sensitivity", "specificity", "roc_auc")}
        out = {k: {mm: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for mm, v in d.items()} for k, d in ent.items()}
        for a, b in (("ibip", "sequential"), ("ibip", "importance_blocked"), ("ibip", "random"),
                     ("ibip|none", "sequential|none"), ("ibip|none", "importance_blocked|none"), ("ibip|none", "random|none"),
                     ("ibip", "ibip|none"), ("sequential", "sequential|none")):
            if a in ent and b in ent:
                d = np.array(ent[a]["accuracy"]) - np.array(ent[b]["accuracy"])
                out[f"{a}_vs_{b}"] = {"diff": float(d.mean()), **corrected_resampled_t(d, nd * 0.8, nd * 0.2)}
        t12[ds] = out
    S["table12"] = t12

    # ---------------- extras (gradients, sizes) and run times from the training runs
    ex_path = os.path.join(OUT, "extras.json")
    if os.path.exists(ex_path):
        S["extras"] = json.load(open(ex_path))
    ft = {}
    for nq, top in ((2, "cnot01"), (3, "cnot_star")):
        h = pick(runs, splits=S5, nq=nq, top=top, alloc="sequential")
        if h:
            ft[f"{nq}q"] = float(np.median([r["fit_seconds"] for r in h.values()]))
    S["fit_seconds_median"] = ft
    S["n_runs"] = len(runs)

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(S, f, indent=1, default=float)
    make_figures(S, runs, by, S5, S20, CV)
    print(f"summary written ({len(runs)} runs, {len(classical)} classical fits)")


def panel_label(ax, label, x=-0.13):
    ax.text(x, 1.03, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig_allocations(by, S20, CV, plt, col):
    """Manuscript Figure 3: four allocations, (a) 20 hold-out splits and (b) 5 x 5-fold CV (per-split dots)."""
    allocs = [a for a in ("sequential", "ibip", "random", "importance_blocked") if all(s in by[a] for s in S20)]
    if not allocs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, ss, label, is_cv in ((axes[0], S20, "(a)", False), (axes[1], CV, "(b)", True)):
        for i, a in enumerate(allocs):
            if not all(s in by[a] for s in ss):
                continue
            v = np.array([by[a][s]["metrics"]["accuracy"] for s in ss])
            jit = np.random.RandomState(i).uniform(-0.18, 0.18, len(v))
            ax.scatter(np.full(len(v), i) + jit, v, s=9, color=col[a], alpha=0.55, lw=0)
            se = v.std(ddof=1) * (np.sqrt(1 / len(v) + 0.25) if is_cv else 1 / np.sqrt(len(v)))
            ci = stats.t.ppf(0.975, len(v) - 1) * se
            ax.errorbar(i, v.mean(), yerr=ci, fmt="o", color="black", ms=4, capsize=4, lw=1.2, zorder=5)
        ax.set_xticks(range(len(allocs)))
        ax.set_xticklabels([ALLOC_NAME[a].replace("Importance-", "Importance-\n") for a in allocs])
        ax.set_xlabel("Allocation strategy")
        panel_label(ax, label)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_allocations.png"), dpi=600)
    plt.close(fig)


def fig_external(S, plt, col):
    """Manuscript Figure 6: allocation strategies on the external datasets."""
    if S.get("table12"):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
        for ax, ds, label in ((axes[0], "parkinsons", "(a)"), (axes[1], "heart_disease", "(b)")):
            d = S["table12"].get(ds, {})
            al = [a for a in ("sequential", "ibip", "random", "importance_blocked") if a in d]
            if not al:
                continue
            mu = [d[a]["accuracy"]["mean"] for a in al]
            ci = [d[a]["accuracy"]["sd"] * stats.t.ppf(0.975, 24) * np.sqrt(1 / 25 + 0.25) for a in al]
            ax.bar(range(len(al)), mu, 0.6, yerr=ci, color=[col[a] for a in al], capsize=3)
            if "SVM (RBF)" in d:
                ax.axhline(d["SVM (RBF)"]["accuracy"]["mean"], ls="--", color="black", lw=0.9, label="RBF-SVM")
                ax.legend(frameon=False, fontsize=8, loc="upper right")
            ax.set_xticks(range(len(al)))
            ax.set_xticklabels([ALLOC_NAME[a].replace("Importance-", "Importance-\n") for a in al])
            ax.set_ylim(50, 100)
            ax.set_xlabel("Allocation strategy")
            ax.text(-0.14, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("Test accuracy (%)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig5_external.png"), dpi=600)
        plt.close(fig)


def fig_topologies(S, plt, col):
    """Manuscript Figure 4: accuracy of the topologies under IBIP and sequential allocation."""
    if "T6_three_qubit" in S and S["T6_three_qubit"]:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [7, 5]}, sharey=True)
        for ax, key, tops, label, xlab in ((axes[0], "T6_three_qubit", CONFIG["topologies_3q"], "(a)", "Three-qubit topology"),
                                           (axes[1], "T5_two_qubit", CONFIG["topologies_2q"], "(b)", "Two-qubit interaction layer")):
            tt = S[key]
            xs = np.arange(len(tops))
            for off, a in ((-0.19, "ibip"), (0.19, "sequential")):
                mu = [tt.get(t, {}).get(a, {}).get("acc", np.nan) for t in tops]
                sd = [tt.get(t, {}).get(a, {}).get("sd", np.nan) for t in tops]
                nn = S.get(key + "_nseeds", 5)
                ci = np.array(sd) * stats.t.ppf(0.975, nn - 1) / np.sqrt(nn)
                ax.bar(xs + off, mu, 0.36, yerr=ci, color=col[a], capsize=2, label=ALLOC_NAME[a],
                       error_kw={"lw": 0.8})
            ax.set_xticks(xs)
            ax.set_xticklabels([TOP_NAME[t] for t in tops], rotation=35, ha="right")
            ax.set_xlabel(xlab)
            panel_label(ax, label, x=-0.17 if label == "(a)" else -0.10)
            ax.grid(axis="y", alpha=0.3)
        lo = min(v.get(a, {}).get("acc", 100) for k in ("T6_three_qubit", "T5_two_qubit") for v in S[k].values() for a in ("ibip", "sequential"))
        axes[0].set_ylim(max(0, lo - 8), 100)
        axes[0].set_ylabel("Test accuracy (%)")
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.legend(h_, l_, loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
        fig.savefig(os.path.join(FIG, "fig4_topologies.png"), dpi=600)
        plt.close(fig)


def fig_optimization(S, plt):
    """Manuscript Figure 5: (a) training loss per optimizer, (b, c) learning-rate x lambda sweeps.
    Drawn at text width (7 in) so that labels stay legible when placed at 6.5 in."""
    opt = S["table11"]["optimizers"]
    if not opt:
        return
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 600}):
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.25, 1, 1.12]})
        ax = axes[0]
        styles = {"SuperGD (exact, default)": ("#2a6f97", "-"), "SuperGD (R1 rule)": ("#2a6f97", ":"),
                  "SGD": ("#6a994e", "--"), "Adam": ("#c8553d", "-.")}
        for lab, (c, ls) in styles.items():
            e = opt.get(f"sequential|{lab}")
            if not e:
                continue
            mu, sd = np.array(e["train_loss_curve"]), np.array(e["train_loss_sd"])
            ep = np.arange(1, len(mu) + 1)
            ax.plot(ep, mu, color=c, ls=ls, lw=1.3, label=lab.replace(" (exact, default)", ", default").replace(" (R1 rule)", ", approximate rule"))
            ax.fill_between(ep, mu - sd, mu + sd, color=c, alpha=0.10, lw=0)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Training BCE loss"); ax.set_yscale("log")
        panel_label(ax, "(a)", x=-0.30)
        ax.legend(frameon=False, fontsize=6.5, loc="upper right"); ax.grid(alpha=0.3)
        allv = [v["acc"] for k in ("sweep", "sweep_ibip") for v in S["table11"].get(k, {}).values()]
        vmin, vmax = (min(allv), max(allv)) if allv else (0, 100)
        im = None
        for ax, key, ttl in ((axes[1], "sweep", "(b)"), (axes[2], "sweep_ibip", "(c)")):
            sw = S["table11"].get(key, {})
            if not sw:
                ax.axis("off"); continue
            grid = np.array([[sw.get(f"{lr}|{lam}", {}).get("acc", np.nan) for lam in CONFIG["sweep_lam"]]
                             for lr in CONFIG["sweep_lr"]])
            im = ax.imshow(grid, cmap="viridis", aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                            color="white" if grid[i, j] < (vmin + vmax) / 2 else "black")
            ax.set_xticks(range(len(CONFIG["sweep_lam"]))); ax.set_xticklabels(CONFIG["sweep_lam"])
            ax.set_yticks(range(len(CONFIG["sweep_lr"]))); ax.set_yticklabels(CONFIG["sweep_lr"])
            ax.set_xlabel(r"Interference strength $\lambda$"); ax.set_ylabel(r"Learning rate $\eta$")
            panel_label(ax, ttl, x=-0.38)
        if im is not None:
            fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        fig.tight_layout(w_pad=1.2)
        fig.savefig(os.path.join(FIG, "fig6_optimization.png"))
        plt.close(fig)


# --------------------------------------------------------------------------- figures
def make_figures(S, runs, by, S5, S20, CV):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    col = {"ibip": "#2a6f97", "sequential": "#c8553d", "importance_blocked": "#8a8a8a", "random": "#6a994e"}

    # Figure 3: four allocations, 20 seeds and 5x5 CV (per-split dots)
    fig_allocations(by, S20, CV, plt, col)

    # Figure 4: topologies (3-qubit and 2-qubit), IBIP vs sequential
    fig_topologies(S, plt, col)

    # Figure 5: external datasets
    fig_external(S, plt, col)

    # Figure 6: convergence (a) training loss per optimizer, (b, c) lr x lambda sweeps
    fig_optimization(S, plt)

    # Figure 7: ranking stability: top-10 frequency of the most frequent features per ranker
    t10 = S.get("table10", {})
    if "xgboost" in t10:
        meths = [x for x in ["xgboost", "random_forest", "mutual_info", "anova_f", "rfe", "grouped_rf", "conditional_rf"] if x in t10]
        freq = t10["xgboost"]["top10_freq"]
        feats = sorted(freq, key=lambda f: (-freq[f], t10["xgboost"]["mean_rank"][f]))[:14]
        M = np.array([[t10[mt]["top10_freq"].get(f, 0.0) for mt in meths] for f in feats]) * 100
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 60 else "black")
        names = {"xgboost": "XGBoost\n(OOF perm.)", "random_forest": "Random\nforest", "mutual_info": "Mutual\ninfo.",
                 "anova_f": "ANOVA F", "rfe": "RFE", "grouped_rf": "Grouped\n(OOF)", "conditional_rf": "Conditional\n(OOF)"}
        ax.set_xticks(range(len(meths)))
        ax.set_xticklabels([names[x] for x in meths], fontsize=7)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels(feats, fontsize=8)
        ax.set_title("Top-10 membership across 20 training splits (%)", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig7_ranking_stability.png"))
        plt.close(fig)


if __name__ == "__main__":
    main()
