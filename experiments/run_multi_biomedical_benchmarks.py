"""
Cross-Dataset Biomedical Generalization Suite (Leakage-Free R2 Edition):
1. Parkinson's Disease (UCI 174): 195 voice recordings across 32 subject IDs (S01..S50).
   Evaluated strictly with 5-fold StratifiedGroupKFold on subject_id so zero subject
   overlap exists between training and test partitions while preserving class balance in every fold.
2. Cleveland Heart Disease (UCI 45): 303 patients, 13 features, 6 missing values preserved as NaN.
   Evaluated across 5 stratified hold-out splits [0, 42, 123, 777, 2025] with SimpleImputer(median)
   and StandardScaler fitted strictly on each training partition.
3. Also includes WDBC and Coimbra for repository completeness.

Generates:
- results/tables/multi_dataset_per_seed.csv
- results/tables/multi_dataset_summary.csv
- results/tables/multi_dataset_paired_stats.csv  (IBIP vs Sequential, Random, and Importance-Blocked)
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from src.dataset import load_biomedical_dataset, get_train_test_data, get_kfold_splits
from src.ranking import compute_xgboost_permutation_ranking, get_feature_allocation
from src.models import QuantumInspiredClassifier
from src.classical_baselines import evaluate_predictions
from src.evaluation import compute_paired_statistics

OUTPUT_TABLES = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "tables")
os.makedirs(OUTPUT_TABLES, exist_ok=True)

SEEDS = [0, 42, 123, 777, 2025]


def multi_benchmark_worker(task):
    (ds_key, ds_title, pos_label, strategy, split_id, X_tr, y_tr, X_te, y_te, alloc, n_qubits) = task

    if strategy == "SVM_RBF":
        clf = SVC(C=1.0, kernel="rbf", probability=True, random_state=split_id)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
        preds = clf.predict(X_te)
    else:
        model = QuantumInspiredClassifier(
            n_qubits=n_qubits,
            topology="cnot_star",
            feature_indices=alloc,
            lr=0.01,
            lam=0.5,
            grad_mode="approx",
            seed=split_id
        )
        model.fit(X_tr, y_tr, epochs=50, fast_grad=True, verbose=False)
        probs = model.predict_proba(X_te)
        preds = model.predict(X_te)

    metrics = evaluate_predictions(y_te, preds, y_prob=probs, positive_label=pos_label)

    return {
        "Dataset": ds_title,
        "Dataset_Key": ds_key,
        "Strategy": strategy,
        "Seed": split_id,
        "Accuracy": metrics["accuracy"] * 100.0,
        "Sensitivity": metrics["sensitivity"] * 100.0,
        "Specificity": metrics["specificity"] * 100.0,
        "Precision": metrics["precision"] * 100.0,
        "F1_Score": metrics["f1_score"] * 100.0,
        "ROC_AUC": metrics["roc_auc"]
    }


def run_cross_dataset_benchmarks(max_workers=10):
    print("=" * 80, flush=True)
    print("RUNNING LEAKAGE-FREE EXTERNAL BENCHMARKS (StratifiedGroupKFold PD + In-Train Heart)", flush=True)
    print("=" * 80, flush=True)

    tasks = []

    # 1. Parkinson's Disease: 5-fold StratifiedGroupKFold on subject_id (zero leakage + both classes per fold)
    Xp, yp, _, groups_p = load_biomedical_dataset("parkinsons", return_groups=True)
    folds_p = get_kfold_splits(Xp, yp, groups=groups_p, n_splits=5, random_state=42)
    print(f"[Parkinson's Disease] {len(Xp)} recordings, {len(np.unique(groups_p))} subject IDs, 5-fold StratifiedGroupKFold", flush=True)
    for fold_idx, (tr_idx, te_idx) in enumerate(folds_p):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(Xp[tr_idx])
        X_te = scaler.transform(Xp[te_idx])
        y_tr, y_te = yp[tr_idx], yp[te_idx]
        rng_seed = SEEDS[fold_idx]
        ranked_idx, _, _ = compute_xgboost_permutation_ranking(X_tr, y_tr, random_state=rng_seed, n_repeats=10, use_oof=True)

        tasks.append(("parkinsons", "Parkinson's Disease", 1, "SVM_RBF", rng_seed, X_tr, y_tr, X_te, y_te, None, 3))
        for strat in ["sequential", "random", "importance_blocked", "ibip"]:
            alloc = get_feature_allocation(Xp.shape[1], 3, method=strat, ranked_indices=ranked_idx, seed=rng_seed)
            tasks.append(("parkinsons", "Parkinson's Disease", 1, strat, rng_seed, X_tr, y_tr, X_te, y_te, alloc, 3))

    # 2. Cleveland Heart Disease: 5 stratified splits, in-train SimpleImputer(median) + StandardScaler
    Xh, yh, _ = load_biomedical_dataset("heart_disease")
    print(f"[Heart Disease] {len(Xh)} patients, {Xh.shape[1]} features, {int(np.isnan(Xh).sum())} raw NaNs, 5-seed in-train imputation", flush=True)
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te, _ = get_train_test_data(Xh, yh, test_size=0.2, random_state=seed)
        ranked_idx, _, _ = compute_xgboost_permutation_ranking(X_tr, y_tr, random_state=seed, n_repeats=10, use_oof=True)
        tasks.append(("heart_disease", "Heart Disease", 1, "SVM_RBF", seed, X_tr, y_tr, X_te, y_te, None, 3))
        for strat in ["sequential", "random", "importance_blocked", "ibip"]:
            alloc = get_feature_allocation(Xh.shape[1], 3, method=strat, ranked_indices=ranked_idx, seed=seed)
            tasks.append(("heart_disease", "Heart Disease", 1, strat, seed, X_tr, y_tr, X_te, y_te, alloc, 3))

    # 3. WDBC & Coimbra (for repository completeness)
    for ds_key, ds_title, pos_label in [("wdbc", "WDBC (Breast Cancer)", 0), ("coimbra", "Coimbra (Biomarkers)", 1)]:
        X, y, _ = load_biomedical_dataset(ds_key)
        for seed in SEEDS:
            X_tr, X_te, y_tr, y_te, _ = get_train_test_data(X, y, test_size=0.2, random_state=seed)
            ranked_idx, _, _ = compute_xgboost_permutation_ranking(X_tr, y_tr, random_state=seed, n_repeats=10, use_oof=True)
            tasks.append((ds_key, ds_title, pos_label, "SVM_RBF", seed, X_tr, y_tr, X_te, y_te, None, 3))
            for strat in ["sequential", "random", "importance_blocked", "ibip"]:
                alloc = get_feature_allocation(X.shape[1], 3, method=strat, ranked_indices=ranked_idx, seed=seed)
                tasks.append((ds_key, ds_title, pos_label, strat, seed, X_tr, y_tr, X_te, y_te, alloc, 3))

    print(f"Executing {len(tasks)} runs across {max_workers} processes...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(multi_benchmark_worker, t) for t in tasks]
        for f in as_completed(futures):
            results.append(f.result())

    df_runs = pd.DataFrame(results).sort_values(["Dataset", "Strategy", "Seed"])
    df_runs.to_csv(os.path.join(OUTPUT_TABLES, "multi_dataset_per_seed.csv"), index=False)

    summary = df_runs.groupby(["Dataset", "Strategy"]).agg({
        "Accuracy": ["mean", "std"],
        "Sensitivity": ["mean", "std"],
        "Specificity": ["mean", "std"],
        "Precision": ["mean", "std"],
        "F1_Score": ["mean", "std"],
        "ROC_AUC": ["mean", "std"]
    }).round(4)
    summary.to_csv(os.path.join(OUTPUT_TABLES, "multi_dataset_summary.csv"))
    print("\n--- Cross-Dataset Multi-Seed Summary Table ---", flush=True)
    print(summary[["Accuracy", "ROC_AUC"]], flush=True)

    # Paired contrasts: IBIP vs Importance-Blocked, IBIP vs Random, IBIP vs Sequential
    paired_rows = []
    for ds_title in ["WDBC (Breast Cancer)", "Parkinson's Disease", "Heart Disease", "Coimbra (Biomarkers)"]:
        sub_ibip = df_runs[(df_runs["Dataset"] == ds_title) & (df_runs["Strategy"] == "ibip")].sort_values("Seed")
        for comp_strat in ["importance_blocked", "random", "sequential"]:
            sub_comp = df_runs[(df_runs["Dataset"] == ds_title) & (df_runs["Strategy"] == comp_strat)].sort_values("Seed")
            stat = compute_paired_statistics(
                sub_ibip["Accuracy"].values, sub_comp["Accuracy"].values,
                name_a="ibip", name_b=comp_strat
            )
            paired_rows.append({
                "Dataset": ds_title,
                "Comparison": f"ibip_vs_{comp_strat}",
                "Mean_IBIP": stat["mean_a"],
                "Mean_Other": stat["mean_b"],
                "Mean_Diff": stat["mean_diff"],
                "CI95_Diff": f"[{stat['ci_95_diff'][0]:.2f}, {stat['ci_95_diff'][1]:.2f}]",
                "t_paired": stat["t_paired"],
                "p_paired": stat["p_paired"],
                "cohen_d": stat["cohen_d"]
            })

    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(os.path.join(OUTPUT_TABLES, "multi_dataset_paired_stats.csv"), index=False)
    print("\n--- Cross-Dataset Paired Statistical Contrasts ---", flush=True)
    print(df_paired.to_string(index=False), flush=True)

    return df_runs, summary, df_paired


if __name__ == "__main__":
    run_cross_dataset_benchmarks()
