"""
Single reproducible pipeline for every quantitative result in the R2 manuscript.

One configuration (CONFIG below) is used for all experiments:
  * exact expectation-level parameter-shift gradients, all parameter groups
    computed first and then updated together (QuantumInspiredClassifier defaults);
  * SuperGD, eta = 0.01, lambda = 0.5, 50 epochs, initialisation seed = split seed;
  * IBIP / importance-blocked rankings from out-of-fold XGBoost permutation
    importance computed inside each training partition (5 inner folds, 20 repeats,
    single-threaded, stable sort), so the ranking never sees test data;
  * scaling (and median imputation where values are missing) fitted on the
    training partition only.

Stages
  python experiments/r2_pipeline.py rankings   # needs xgboost; fills results/r2/rankings_cache.json
  python experiments/r2_pipeline.py runs -j 12  # all model fits; resumable (results/r2/runs.jsonl)
  python experiments/r2_analyze.py              # tables, statistics and figures from runs.jsonl

Rankings are cached by a SHA-256 hash of the exact training matrix, labels and
ranking settings. The cache is committed, so every model fit can be re-run on a
machine without XGBoost; with XGBoost installed, `rankings --verify` recomputes
each cached ranking and checks that it is identical.
"""

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import argparse
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src.dataset import load_biomedical_dataset
from src.evaluation import compute_classification_metrics
from src.models import QuantumInspiredClassifier, bce_loss
from src.ranking import compute_feature_ranking, get_feature_allocation

OUT = os.path.join(ROOT, "results", "r2")
os.makedirs(OUT, exist_ok=True)
CACHE_PATH = os.path.join(OUT, "rankings_cache.json")
RUNS_PATH = os.environ.get("R2_RUNS", os.path.join(OUT, "runs.jsonl"))

CONFIG = {
    "epochs": 50,
    "lr": 0.01,
    "lam": 0.5,
    "optimizer": "supergd",
    "grad_mode": "exact",
    "rank_method": "xgboost",          # OOF XGBoost permutation importance
    "rank_repeats": 20,
    "seeds5": [0, 42, 123, 777, 2025],
    "seeds20": list(range(20)),
    "cv_repeats": [42, 43, 44, 45, 46],  # repeated stratified 5-fold CV
    "n_folds": 5,
    "test_size": 0.2,
    "topologies_3q": ["cnot_star", "cnot_chain", "cnot_ring", "full_mesh", "swap_star", "swap_chain", "none"],
    "topologies_2q": ["swap", "sqrtswap", "iswap", "cnot01", "none"],
    "allocations": ["ibip", "sequential", "importance_blocked", "random"],
    "alt_rankers": ["xgboost_in_sample", "random_forest", "mutual_info", "anova_f", "rfe"],
    "sweep_lr": [0.001, 0.003, 0.01, 0.03, 0.1],
    "sweep_lam": [0.0, 0.25, 0.5, 0.75, 1.0],
    "init_seeds": list(range(1000, 1010)),
}
POS_LABEL = {"wdbc": 0, "parkinsons": 1, "heart_disease": 1}  # WDBC: malignant (y=0) is positive


# --------------------------------------------------------------------------- data and splits
_DATA = {}


def get_data(name):
    if name not in _DATA:
        X, y, feats, groups = load_biomedical_dataset(name, return_groups=True)
        _DATA[name] = (X, y, feats, groups)
    return _DATA[name]


def build_splits():
    """Deterministic list of every train/test partition used in R2."""
    splits = {}
    X, y, _, _ = get_data("wdbc")
    idx = np.arange(len(y))
    for s in sorted(set(CONFIG["seeds20"]) | set(CONFIG["seeds5"])):
        tr, te = train_test_split(idx, test_size=CONFIG["test_size"], random_state=s, stratify=y)
        splits[f"wdbc|hold|{s}"] = dict(dataset="wdbc", train=tr, test=te, rank_rs=s, init=s)
    for r in CONFIG["cv_repeats"]:
        skf = StratifiedKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=r)
        for k, (tr, te) in enumerate(skf.split(X, y), 1):
            splits[f"wdbc|cv{r}|{k}"] = dict(dataset="wdbc", train=tr, test=te, rank_rs=r, init=r + k)
    for name in ("parkinsons", "heart_disease"):
        Xd, yd, _, g = get_data(name)
        for r in CONFIG["cv_repeats"]:
            if name == "parkinsons":
                cv = StratifiedGroupKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=r)
                it = cv.split(Xd, yd, groups=g)
            else:
                cv = StratifiedKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=r)
                it = cv.split(Xd, yd)
            for k, (tr, te) in enumerate(it, 1):
                splits[f"{name}|cv{r}|{k}"] = dict(dataset=name, train=tr, test=te, rank_rs=r, init=r + k)
    return splits


def prepare(split):
    X, y, _, _ = get_data(split["dataset"])
    Xtr, Xte = X[split["train"]].copy(), X[split["test"]].copy()
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        imp = SimpleImputer(strategy="median").fit(Xtr)
        Xtr, Xte = imp.transform(Xtr), imp.transform(Xte)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), y[split["train"]], y[split["test"]]


# --------------------------------------------------------------------------- ranking cache
def rank_key(Xtr, ytr, method, rs):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(Xtr, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(ytr, dtype=np.int64).tobytes())
    h.update(f"{method}|{rs}|{CONFIG['rank_repeats']}".encode())
    return h.hexdigest()


def load_cache():
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cache = json.load(f)
    extra = os.path.join(OUT, "rankings_cache_extra.json")   # rankings computed on another machine
    if os.path.exists(extra):
        with open(extra) as f:
            for k, v in json.load(f).items():
                cache.setdefault(k, v)
    return cache


def get_ranking(Xtr, ytr, method, rs, cache):
    key = rank_key(Xtr, ytr, method, rs)
    if key in cache:
        return np.array(cache[key]["ranked"], dtype=int), key
    ranked, scores = compute_feature_ranking(Xtr, ytr, method=method, random_state=rs,
                                             n_repeats=CONFIG["rank_repeats"])
    cache[key] = {"method": method, "rs": int(rs), "ranked": [int(i) for i in ranked],
                  "scores": [float(v) for v in scores]}
    return np.asarray(ranked, dtype=int), key


# --------------------------------------------------------------------------- task list
def task(split_id, nq=3, top="cnot_star", alloc="sequential", ranker="xgboost", opt="supergd",
         gm="exact", lr=None, lam=None, init=None, legacy=False, traj=False, group=""):
    return dict(split=split_id, nq=nq, top=top, alloc=alloc,
                ranker=ranker if alloc in ("ibip", "importance_blocked") else "-",
                opt=opt, gm=gm, lr=CONFIG["lr"] if lr is None else lr,
                lam=CONFIG["lam"] if lam is None else lam, init=init, legacy=legacy,
                traj=traj, group=group)


def run_id(t):
    return "|".join(str(t[k]) for k in ("split", "nq", "top", "alloc", "ranker", "opt", "gm",
                                         "lr", "lam", "init", "legacy"))


def build_tasks(splits):
    C = CONFIG
    T = []
    hold = sorted(set(C["seeds20"]) | set(C["seeds5"]))
    # E1: CNOT-Star, four allocations, 24 hold-out seeds (covers the 5- and 20-seed analyses)
    for s in hold:
        for a in C["allocations"]:
            T.append(task(f"wdbc|hold|{s}", alloc=a, traj=s in C["seeds5"], group="E1"))
    # E2: remaining three-qubit topologies and all two-qubit layers, IBIP vs sequential, 5 seeds
    for s in C["seeds5"]:
        for top in C["topologies_3q"][1:]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|hold|{s}", top=top, alloc=a, group="E2"))
        for top in C["topologies_2q"]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|hold|{s}", nq=2, top=top, alloc=a, group="E2"))
    # E3: repeated stratified 5-fold CV (5 x 5) for CNOT-Star, four allocations
    for r in C["cv_repeats"]:
        for k in range(1, C["n_folds"] + 1):
            for a in C["allocations"]:
                T.append(task(f"wdbc|cv{r}|{k}", alloc=a, group="E3"))
    # E4: single 5-fold CV for every topology (IBIP vs sequential)
    r0 = C["cv_repeats"][0]
    for k in range(1, C["n_folds"] + 1):
        for top in C["topologies_3q"][1:]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|cv{r0}|{k}", top=top, alloc=a, group="E4"))
        for top in C["topologies_2q"]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|cv{r0}|{k}", nq=2, top=top, alloc=a, group="E4"))
    # E5: alternative importance measures for IBIP (5 seeds)
    for s in C["seeds5"]:
        for rk in C["alt_rankers"]:
            T.append(task(f"wdbc|hold|{s}", alloc="ibip", ranker=rk, group="E5"))
    # E6: optimizers (SGD, Adam, R1 SuperGD rule) for sequential and IBIP, 5 seeds, with curves
    for s in C["seeds5"]:
        for a in ("sequential", "ibip"):
            T.append(task(f"wdbc|hold|{s}", alloc=a, opt="sgd", traj=True, group="E6"))
            T.append(task(f"wdbc|hold|{s}", alloc=a, opt="adam", traj=True, group="E6"))
            T.append(task(f"wdbc|hold|{s}", alloc=a, gm="approx", legacy=True, traj=True, group="E6"))
    # E7: initialisation variability on a fixed split (seed 42), three optimizers
    for i in C["init_seeds"]:
        for o in ("supergd", "adam", "sgd"):
            T.append(task("wdbc|hold|42", alloc="sequential", opt=o, init=i, group="E7"))
    # E8: learning-rate x interference-strength sweep, sequential CNOT-Star, 5 seeds
    for s in C["seeds5"]:
        for lr in C["sweep_lr"]:
            for lam in C["sweep_lam"]:
                T.append(task(f"wdbc|hold|{s}", alloc="sequential", lr=lr, lam=lam, group="E8"))
    # E9: external datasets, repeated (grouped for Parkinson's) 5-fold CV, four allocations
    for name in ("parkinsons", "heart_disease"):
        for r in C["cv_repeats"]:
            for k in range(1, C["n_folds"] + 1):
                for a in C["allocations"]:
                    T.append(task(f"{name}|cv{r}|{k}", alloc=a, group="E9"))
    # ---- additions in the final revision (address the stated limitations) ----
    # E10: grouped (cluster-wise) out-of-fold permutation importance for correlated features
    wd = [f"wdbc|hold|{s}" for s in hold] + [f"wdbc|cv{r}|{k}" for r in C["cv_repeats"] for k in range(1, C["n_folds"] + 1)]
    for sid in wd:
        for a in ("ibip", "importance_blocked"):
            T.append(task(sid, alloc=a, ranker="grouped_rf", group="E10"))
        T.append(task(sid, alloc="ibip", ranker="conditional_rf", group="E10"))
    # E11: learning-rate x interference-strength sweep for IBIP (5 seeds)
    for s in C["seeds5"]:
        for lr in C["sweep_lr"]:
            for lam in C["sweep_lam"]:
                T.append(task(f"wdbc|hold|{s}", alloc="ibip", lr=lr, lam=lam, group="E11"))
    # E12: topology suites extended to 20 hold-out seeds
    for s in C["seeds20"]:
        for top in C["topologies_3q"]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|hold|{s}", top=top, alloc=a, group="E12"))
        for top in C["topologies_2q"]:
            for a in ("ibip", "sequential"):
                T.append(task(f"wdbc|hold|{s}", nq=2, top=top, alloc=a, group="E12"))
    # E13: external datasets with the Independent (uncoupled) circuit
    for name in ("parkinsons", "heart_disease"):
        for r in C["cv_repeats"]:
            for k in range(1, C["n_folds"] + 1):
                for a in C["allocations"]:
                    T.append(task(f"{name}|cv{r}|{k}", top="none", alloc=a, group="E13"))
    # E14: four-way allocation comparison with the uncoupled (Independent) circuit on WDBC, 20 seeds
    for s in C["seeds20"]:
        for a in C["allocations"]:
            T.append(task(f"wdbc|hold|{s}", top="none", alloc=a, group="E14"))
    # de-duplicate (identical configurations requested by several experiments run once)
    seen, out = {}, []
    for t in T:
        rid = run_id(t)
        if rid in seen:
            seen[rid]["traj"] = seen[rid]["traj"] or t["traj"]
            seen[rid]["groups"].append(t["group"])
            continue
        t["groups"] = [t.pop("group")]
        seen[rid] = t
        out.append(t)
    return out


# --------------------------------------------------------------------------- one model fit
_SPLITS = None
_CACHE = None


def _init_worker():
    global _SPLITS, _CACHE
    _SPLITS = build_splits()
    _CACHE = load_cache()


def execute(t):
    global _SPLITS, _CACHE
    if _SPLITS is None:
        _init_worker()
    sp = _SPLITS[t["split"]]
    Xtr, Xte, ytr, yte = prepare(sp)
    D = Xtr.shape[1]
    rkey = None
    ranked = None
    if t["alloc"] in ("ibip", "importance_blocked"):
        key = rank_key(Xtr, ytr, t["ranker"], sp["rank_rs"])
        if key not in _CACHE:
            raise RuntimeError(f"ranking missing from cache for {t['split']} / {t['ranker']}; "
                               f"run the 'rankings' stage first")
        ranked = np.array(_CACHE[key]["ranked"], dtype=int)
        rkey = key
    init = sp["init"] if t["init"] is None else t["init"]
    alloc = get_feature_allocation(D, t["nq"], t["alloc"], ranked_indices=ranked, seed=init)
    clf = QuantumInspiredClassifier(n_qubits=t["nq"], topology=t["top"], feature_indices=alloc,
                                    lr=t["lr"], lam=t["lam"], optimizer=t["opt"], grad_mode=t["gm"],
                                    seed=init, legacy_r1=t["legacy"])
    t0 = time.perf_counter()
    if t["traj"]:
        hist = clf.fit(Xtr, ytr, epochs=CONFIG["epochs"], X_val=Xte, y_val=yte)
    else:
        hist = clf.fit(Xtr, ytr, epochs=CONFIG["epochs"])
        hist = {"train_loss": hist[0]}
    fit_s = time.perf_counter() - t0
    prob = clf.predict_proba(Xte)                 # P(y = 1)
    pred = (prob >= 0.5).astype(int)
    m = compute_classification_metrics(yte, pred, prob, positive_label=POS_LABEL[sp["dataset"]])
    rec = dict(t)
    rec.update({
        "id": run_id(t), "dataset": sp["dataset"], "init_used": int(init), "ranking_key": rkey,
        "alloc_indices": [[int(i) for i in a] for a in alloc],
        "metrics": m, "fit_seconds": fit_s,
        "test_index": [int(i) for i in sp["test"]], "y_test": [int(v) for v in yte],
        "prob_y1": [float(v) for v in prob],
        "train_loss": [float(v) for v in hist["train_loss"]],
        "val_loss": [float(v) for v in hist.get("val_loss", [])],
        "val_acc": [float(v) for v in hist.get("val_acc", [])],
        "final_params": {"beta": clf.beta.tolist(), "bias": float(np.asarray(clf.bias).ravel()[0]),
                          "enc": clf.enc.tolist(), "var": clf.var.tolist()},
    })
    return rec


# --------------------------------------------------------------------------- stages
def stage_rankings(verify=False, jobs=1):
    import sklearn
    splits = build_splits()
    cache = load_cache()
    needed = []
    hold = sorted(set(CONFIG["seeds20"]) | set(CONFIG["seeds5"]))
    for sid, sp in splits.items():
        needed.append((sid, "xgboost"))
    # alternative rankers on every WDBC hold-out split (stability analysis + E5)
    for s in hold:
        for rk in CONFIG["alt_rankers"]:
            needed.append((f"wdbc|hold|{s}", rk))
    # grouped (cluster-wise) importance on every WDBC split (E10)
    for sid in splits:
        if sid.startswith("wdbc|"):
            needed.append((sid, "grouped_rf"))
            needed.append((sid, "conditional_rf"))
    # ranking-RNG stability on the fixed split 42: XGBoost with ten different seeds
    extra_rs = [(f"wdbc|hold|42", "xgboost", rs) for rs in range(100, 110)]
    n_new = n_ver = 0
    t0 = time.time()
    for item in [(a, b, None) for a, b in needed] + extra_rs:
        sid, method, rs = item
        sp = splits[sid]
        Xtr, Xte, ytr, yte = prepare(sp)
        rs = sp["rank_rs"] if rs is None else rs
        key = rank_key(Xtr, ytr, method, rs)
        if key in cache and not verify:
            continue
        ranked, scores = compute_feature_ranking(Xtr, ytr, method=method, random_state=rs,
                                                 n_repeats=CONFIG["rank_repeats"])
        entry = {"method": method, "rs": int(rs), "split": sid, "ranked": [int(i) for i in ranked],
                 "scores": [float(v) for v in scores]}
        if key in cache:
            same = cache[key]["ranked"] == entry["ranked"] and np.allclose(cache[key]["scores"], entry["scores"], rtol=0, atol=1e-12)
            if not same:
                raise SystemExit(f"VERIFY FAILED: {sid} {method} rs={rs}")
            n_ver += 1
        else:
            cache[key] = entry
            n_new += 1
            if n_new % 10 == 0:
                print(f"  {n_new} rankings computed ({time.time() - t0:.0f}s)", flush=True)
                with open(CACHE_PATH, "w") as f:
                    json.dump(cache, f)
    try:
        import xgboost
        xv = xgboost.__version__
    except ImportError:
        xv = None
    meta = cache.get("_meta", {})
    meta.update({"xgboost": xv, "sklearn": sklearn.__version__, "numpy": np.__version__,
                 "rank_repeats": CONFIG["rank_repeats"]})
    cache["_meta"] = meta
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f)
    print(f"rankings: {n_new} new, {n_ver} verified identical, {len(cache) - 1} cached")


def stage_runs(jobs, only=None, limit=None, no_rank=False, reverse=False):
    splits = build_splits()
    tasks = build_tasks(splits)
    if only:
        tasks = [t for t in tasks if set(t["groups"]) & set(only)]
    done = set()
    if os.path.exists(RUNS_PATH):
        with open(RUNS_PATH) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    todo = [t for t in tasks if run_id(t) not in done]
    if no_rank:  # machines without XGBoost: run only fits that need no importance ranking
        todo = [t for t in todo if t["alloc"] in ("sequential", "random")]
    # heavy (3-qubit WDBC) first for better load balancing
    prio = {"E1": 0, "E3": 1, "E9": 2, "E2": 3, "E5": 4, "E6": 5, "E4": 6, "E7": 7, "E8": 8,
            "E10": 9, "E13": 10, "E12": 11, "E11": 12, "E14": 13}
    todo.sort(key=lambda t: min(prio[g] for g in t["groups"]), reverse=reverse)
    if limit:
        todo = todo[:limit]
    print(f"{len(tasks)} tasks, {len(done & {run_id(t) for t in tasks})} already done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with open(RUNS_PATH, "a") as fout:
        if jobs <= 1:
            for i, t in enumerate(todo, 1):
                rec = execute(t)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(f"[{i}/{len(todo)}] {rec['id']} acc={rec['metrics']['accuracy']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker) as ex:
                futs = {ex.submit(execute, t): t for t in todo}
                for i, fu in enumerate(as_completed(futs), 1):
                    rec = fu.result()
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if i % 10 == 0 or i == len(todo):
                        el = time.time() - t0
                        print(f"[{i}/{len(todo)}] {el / 60:.1f} min elapsed, ~{el / i * (len(todo) - i) / 60:.1f} min left", flush=True)


# --------------------------------------------------------------------------- classical baselines
CLASSICAL_PATH = os.path.join(OUT, "classical.jsonl")


def classical_models(rs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, RidgeClassifier
    from sklearn.svm import SVC
    m = {
        "SVM (RBF)": SVC(C=1.0, kernel="rbf", probability=True, random_state=rs),
        "SVM (Linear)": SVC(C=1.0, kernel="linear", probability=True, random_state=rs),
        "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=rs),
        "Ridge Classifier": RidgeClassifier(alpha=1.0, random_state=rs),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=rs, n_jobs=1),
    }
    try:
        import xgboost as xgb
        m["XGBoost"] = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, subsample=0.8,
                                         colsample_bytree=0.8, eval_metric="logloss", random_state=rs, n_jobs=1)
    except ImportError:
        pass
    return m


def stage_classical():
    splits = build_splits()
    with open(CLASSICAL_PATH, "w") as fout:
        for sid, sp in splits.items():
            Xtr, Xte, ytr, yte = prepare(sp)
            for name, mdl in classical_models(sp["init"]).items():
                t0 = time.perf_counter()
                mdl.fit(Xtr, ytr)
                fit_s = time.perf_counter() - t0
                if hasattr(mdl, "predict_proba"):
                    prob = mdl.predict_proba(Xte)[:, 1]
                else:  # ridge: decision function mapped through a logistic link (ranking only)
                    prob = 1.0 / (1.0 + np.exp(-mdl.decision_function(Xte)))
                pred = mdl.predict(Xte).astype(int)
                m = compute_classification_metrics(yte, pred, prob, positive_label=POS_LABEL[sp["dataset"]])
                fout.write(json.dumps({"split": sid, "dataset": sp["dataset"], "model": name, "metrics": m,
                                       "fit_seconds": fit_s, "test_index": [int(i) for i in sp["test"]],
                                       "y_test": [int(v) for v in yte], "pred": [int(v) for v in pred],
                                       "prob_y1": [float(v) for v in prob]}) + "\n")
    print("classical baselines written to", CLASSICAL_PATH)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["rankings", "runs", "classical", "list"])
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-rank", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    if a.stage == "rankings":
        stage_rankings(verify=a.verify)
    elif a.stage == "classical":
        stage_classical()
    elif a.stage == "list":
        ts = build_tasks(build_splits())
        from collections import Counter
        print(len(ts), Counter(g for t in ts for g in t["groups"]))
        print(Counter((t["nq"], t["split"].split("|")[0]) for t in ts))
    else:
        stage_runs(a.jobs, only=a.only, limit=a.limit, no_rank=a.no_rank, reverse=a.reverse)
