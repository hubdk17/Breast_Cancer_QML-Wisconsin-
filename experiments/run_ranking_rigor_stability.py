"""
Experiments for Reviewer Comment 3:
1. Bit-identical determinism check of single-threaded OOF XGBoost permutation importance.
2. Stability of feature rankings across:
   (a) 10 random ranking seeds on fixed split 42, and
   (b) 10 independent 80:20 stratified splits (seeds 0..9).
   Uses corrected rank-vector Spearman rho, Top-5 and Top-10 Jaccard, and top-feature frequencies.
3. Sensitivity of IBIP 3-qubit CNOT-Star QIVC to 5 ranking criteria across standard 5 seeds
   [0, 42, 123, 777, 2025] with positive_label=0 (Malignant positive).
"""

import os
import sys
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import (
    compute_feature_ranking, evaluate_ranking_stability, get_feature_allocation
)
from src.models import QuantumInspiredClassifier
from src.evaluation import compute_classification_metrics

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "ranking_rigor")
os.makedirs(RESULTS_DIR, exist_ok=True)
SEEDS_5 = [0, 42, 123, 777, 2025]


def run_determinism_check(X_train, y_train):
    r1, s1 = compute_feature_ranking(X_train, y_train, method="xgboost", random_state=42, n_repeats=15)
    r2, s2 = compute_feature_ranking(X_train, y_train, method="xgboost", random_state=42, n_repeats=15)
    identical_order = bool(np.array_equal(r1, r2))
    max_score_diff = float(np.max(np.abs(s1 - s2)))
    assert identical_order and max_score_diff == 0.0, (
        f"Determinism check failed: identical={identical_order}, diff={max_score_diff}"
    )
    print(f"[Determinism Check] Repeated OOF XGBoost runs bit-identical: order={identical_order}, max_diff={max_score_diff:.1e}", flush=True)
    return {"identical_order": identical_order, "max_score_diff": max_score_diff}


def _summarize_rankings(rankings, f_names, n_runs):
    stab_top5 = evaluate_ranking_stability(rankings, top_k=5)
    stab_top10 = evaluate_ranking_stability(rankings, top_k=10)

    freq_table = []
    for idx, freq in sorted(
        stab_top10["topk_frequencies"].items(),
        key=lambda item: (-item[1], stab_top10["mean_ranks"][item[0]])
    ):
        freq_table.append({
            "feature_index": int(idx),
            "feature_name": str(f_names[idx]),
            "frequency": float(freq),
            "mean_rank": float(stab_top10["mean_ranks"][idx])
        })

    return {
        "n_runs": int(n_runs),
        "mean_spearman_rho": float(stab_top10["mean_spearman_rho"]),
        "std_spearman_rho": float(stab_top10["std_spearman_rho"]),
        "top5_jaccard_mean": float(stab_top5["mean_topk_jaccard"]),
        "top5_jaccard_std": float(stab_top5["std_topk_jaccard"]),
        "top10_jaccard_mean": float(stab_top10["mean_topk_jaccard"]),
        "top10_jaccard_std": float(stab_top10["std_topk_jaccard"]),
        "top10_feature_frequencies": freq_table
    }


def run_ranking_stability_analysis():
    print("=" * 72, flush=True)
    print("STEP 1: Ranking Determinism & Stability Analysis on WDBC", flush=True)
    print("=" * 72, flush=True)

    X, y, f_names = load_biomedical_dataset("wdbc")
    X_train_42, _, y_train_42, _, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)

    det_res = run_determinism_check(X_train_42, y_train_42)

    methods = ["xgboost", "xgboost_in_sample", "random_forest", "mutual_info", "anova_f", "rfe"]
    seed_list = list(range(10))

    stability_results = {
        "determinism_check": det_res,
        "fixed_split_seed_stability": {},
        "across_splits_stability": {}
    }

    # (a) Varying ranker RNG seeds on fixed training split (seed 42)
    for method in methods:
        rankings_seed = []
        for s in seed_list:
            ranked, _ = compute_feature_ranking(X_train_42, y_train_42, method=method, random_state=s, n_repeats=15)
            rankings_seed.append(ranked)
        summary_s = _summarize_rankings(rankings_seed, f_names, len(seed_list))
        stability_results["fixed_split_seed_stability"][method] = summary_s

        # (b) Varying 80:20 data splits across 10 seeds
        rankings_split = []
        for s in seed_list:
            X_tr_s, _, y_tr_s, _, _ = get_train_test_data(X, y, test_size=0.2, random_state=s)
            ranked, _ = compute_feature_ranking(X_tr_s, y_tr_s, method=method, random_state=s, n_repeats=15)
            rankings_split.append(ranked)
        summary_sp = _summarize_rankings(rankings_split, f_names, len(seed_list))
        stability_results["across_splits_stability"][method] = summary_sp

        print(f"\n[{method.upper()}]", flush=True)
        print(f"  Fixed split (10 RNG seeds) : rho={summary_s['mean_spearman_rho']:.4f}+/-{summary_s['std_spearman_rho']:.4f} | Top-5 J={summary_s['top5_jaccard_mean']:.4f} | Top-10 J={summary_s['top10_jaccard_mean']:.4f}", flush=True)
        print(f"  Across 10 splits (80:20)   : rho={summary_sp['mean_spearman_rho']:.4f}+/-{summary_sp['std_spearman_rho']:.4f} | Top-5 J={summary_sp['top5_jaccard_mean']:.4f} | Top-10 J={summary_sp['top10_jaccard_mean']:.4f}", flush=True)
        top_preview = [(e["feature_name"], round(e["frequency"], 2), round(e["mean_rank"], 1)) for e in summary_sp["top10_feature_frequencies"][:5]]
        print(f"  Top-10 frequent features   : {top_preview}", flush=True)

    with open(os.path.join(RESULTS_DIR, "ranking_stability.json"), "w") as f:
        json.dump(stability_results, f, indent=2)

    return stability_results


def _sens_worker(args):
    method, seed = args
    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=seed)
    ranked, _ = compute_feature_ranking(X_train, y_train, method=method, random_state=seed, n_repeats=15)
    qubit_idx = get_feature_allocation(30, 3, method="ibip", ranked_indices=ranked)

    clf = QuantumInspiredClassifier(
        n_qubits=3,
        topology="cnot_star",
        feature_indices=qubit_idx,
        lr=0.01,
        lam=0.5,
        optimizer="supergd",
        grad_mode="exact",
        seed=seed
    )
    clf.fit(X_train, y_train, epochs=50, verbose=False)
    probs = clf.predict_proba(X_test)
    preds = clf.predict(X_test, threshold=0.5)
    m = compute_classification_metrics(y_test, preds, probs, positive_label=0)
    return {
        "method": method,
        "seed": seed,
        "accuracy": m["accuracy"],
        "sensitivity": m["sensitivity"],
        "specificity": m["specificity"],
        "precision": m["precision"],
        "f1": m["f1"],
        "roc_auc": m["roc_auc"],
        "brier": m["brier"]
    }


def run_ranking_sensitivity_to_classifier(max_workers=8):
    print("\n" + "=" * 72, flush=True)
    print("STEP 2: IBIP Classifier Sensitivity Across Ranking Criteria (Standard 5 Seeds, Malignant=Pos)", flush=True)
    print("=" * 72, flush=True)

    methods = ["xgboost", "random_forest", "mutual_info", "anova_f", "rfe"]
    tasks = [(method, seed) for method in methods for seed in SEEDS_5]

    rows_by_method = {m: [] for m in methods}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_sens_worker, t) for t in tasks]
        for f in as_completed(futures):
            r = f.result()
            rows_by_method[r["method"]].append(r)

    results = {}
    for method in methods:
        runs = sorted(rows_by_method[method], key=lambda d: d["seed"])
        accs = [d["accuracy"] for d in runs]
        sens = [d["sensitivity"] for d in runs]
        specs = [d["specificity"] for d in runs]
        f1s = [d["f1"] for d in runs]
        aucs = [d["roc_auc"] for d in runs]

        results[method] = {
            "seeds": SEEDS_5,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "sensitivity_mean": float(np.mean(sens)),
            "sensitivity_std": float(np.std(sens, ddof=1)),
            "specificity_mean": float(np.mean(specs)),
            "specificity_std": float(np.std(specs, ddof=1)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s, ddof=1)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs, ddof=1)),
            "per_seed": runs
        }
        print(
            f"  {method:15s} -> Acc: {np.mean(accs):.2f}+/-{np.std(accs, ddof=1):.2f}% | "
            f"Sens: {np.mean(sens):.2f}% | Spec: {np.mean(specs):.2f}% | AUC: {np.mean(aucs):.4f}",
            flush=True
        )

    with open(os.path.join(RESULTS_DIR, "ranking_sensitivity_classifier.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    run_ranking_stability_analysis()
    run_ranking_sensitivity_to_classifier()
