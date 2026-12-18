"""
R2 checks that need no model training sweep (run anywhere, no XGBoost needed):
  1. gradient verification: parameter-shift gradients (exact and the R1 estimator)
     against central finite differences, on WDBC training samples, at the
     initial parameters and after 5 training epochs;
  2. SuperGD with lambda = 0 must reproduce plain SGD exactly;
  3. parameter counts, model storage and per-sample inference latency.
Writes results/r2/extras.json.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import json
import platform
import time

import numpy as np

from r2_pipeline import OUT, build_splits, classical_models, prepare
from src.models import QuantumInspiredClassifier
from src.ranking import get_feature_allocation


def grad_check(clf, X, y, idx, eps=1e-6):
    out = {}
    for mode in ("exact", "approx"):
        errs, coss = [], []
        for i in idx:
            r = clf.check_gradients_finite_difference(X[i], y[i], eps=eps, grad_mode=mode)
            errs.append(r["max_absolute_error"])
            coss.append(r["cosine_similarity"])
        out[mode] = {"max_abs_error": float(np.max(errs)), "mean_cosine": float(np.mean(coss)),
                     "min_cosine": float(np.min(coss))}
    return out


def main():
    sp = build_splits()["wdbc|hold|42"]
    Xtr, Xte, ytr, yte = prepare(sp)
    res = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version()}

    # 1. gradients
    idx = list(range(10))
    g = {}
    for nq, top in ((3, "cnot_star"), (3, "full_mesh"), (2, "cnot01")):
        alloc = get_feature_allocation(30, nq, "sequential")
        clf = QuantumInspiredClassifier(n_qubits=nq, topology=top, feature_indices=alloc, seed=42)
        at_init = grad_check(clf, Xtr, ytr, idx)
        clf.fit(Xtr, ytr, epochs=5)
        trained = grad_check(clf, Xtr, ytr, idx)
        g[f"{nq}q_{top}"] = {"n_params": int(sum(len(w) for w in clf.W) + 3 * nq + 1),
                             "at_init": at_init, "after_5_epochs": trained}
    res["gradient_check"] = {"epsilon": 1e-6, "samples": len(idx), "configs": g}

    # 2. SuperGD(lambda = 0) == SGD
    alloc = get_feature_allocation(30, 3, "sequential")
    a = QuantumInspiredClassifier(3, "cnot_star", alloc, lam=0.0, optimizer="supergd", seed=7)
    b = QuantumInspiredClassifier(3, "cnot_star", alloc, optimizer="sgd", seed=7)
    a.fit(Xtr[:60], ytr[:60], epochs=2)
    b.fit(Xtr[:60], ytr[:60], epochs=2)
    res["supergd_lambda0_equals_sgd"] = bool(np.allclose(a.predict_proba(Xte), b.predict_proba(Xte), atol=0, rtol=0))

    # 3. sizes and latency
    def latency(fn, n=300):
        fn(Xte[:1])
        ts = []
        for i in range(n):
            x = Xte[i % len(Xte): i % len(Xte) + 1]
            t0 = time.perf_counter()
            fn(x)
            ts.append((time.perf_counter() - t0) * 1e6)
        return float(np.median(ts)), float(np.percentile(ts, 90))

    sizes = {}
    for nq, top in ((2, "cnot01"), (3, "cnot_star")):
        alloc = get_feature_allocation(30, nq, "sequential")
        clf = QuantumInspiredClassifier(nq, top, alloc, seed=42)
        eps_ = []
        for _ in range(3):
            t0 = time.perf_counter()
            clf.fit(Xtr, ytr, epochs=1)
            eps_.append(time.perf_counter() - t0)
        epoch_s = float(np.median(eps_))
        med, p90 = latency(clf.predict_proba)
        sizes[f"QIVC {nq}-qubit"] = {"stored_values": int(sum(len(w) for w in clf.W) + 3 * nq + 1),
                                    "one_epoch_seconds": epoch_s, "latency_us_median": med, "latency_us_p90": p90}
    for name, m in classical_models(42).items():
        m.fit(Xtr, ytr)                      # warm-up fit
        ts_fit = []
        for _ in range(5):
            t0 = time.perf_counter()
            m.fit(Xtr, ytr)
            ts_fit.append(time.perf_counter() - t0)
        fit_s = float(np.median(ts_fit))
        fn = m.predict_proba if hasattr(m, "predict_proba") else m.decision_function
        med, p90 = latency(fn)
        if hasattr(m, "support_vectors_"):
            stored = int(m.support_vectors_.size + m.dual_coef_.size + m.intercept_.size)
            note = f"{m.support_vectors_.shape[0]} support vectors"
        elif hasattr(m, "estimators_"):
            nodes = sum(t.tree_.node_count for t in m.estimators_)
            stored, note = int(nodes), f"{nodes} tree nodes"
        elif hasattr(m, "get_booster"):
            df = m.get_booster().trees_to_dataframe()
            stored, note = int(len(df)), f"{len(df)} tree nodes"
        else:
            stored, note = int(m.coef_.size + np.size(m.intercept_)), "weights + bias"
        sizes[name] = {"stored_values": stored, "note": note, "fit_seconds": fit_s,
                       "latency_us_median": med, "latency_us_p90": p90}
    res["model_sizes"] = sizes
    with open(os.path.join(OUT, "extras.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
