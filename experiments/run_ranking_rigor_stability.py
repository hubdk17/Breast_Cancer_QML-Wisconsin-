"""
Experiments for Reviewer Comment 3:
1. Deterministic out-of-fold permutation importance within training data.
2. Stability of feature rankings across multiple random seeds (Spearman rho, Jaccard).
3. Top-ranked feature frequencies across seeds.
4. Sensitivity of IBIP classification performance to alternative ranking metrics:
   - XGBoost (OOF permutation)
   - XGBoost (In-sample permutation)
   - Random Forest (Permutation)
   - Mutual Information (Information theoretic)
   - ANOVA F-score (Linear filter)
   - Recursive Feature Elimination (RFE)
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import (
    compute_feature_ranking, evaluate_ranking_stability, get_feature_allocation
)
from src.models import QuantumInspiredClassifier
from src.evaluation import compute_classification_metrics

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "ranking_rigor")
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_ranking_stability_analysis(n_seeds=10):
    print("=" * 70)
    print("STEP 1: Ranking Stability Analysis across Random Seeds (WDBC)")
    print("=" * 70)
    
    X, y, f_names = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)
    
    methods = ["xgboost", "random_forest", "mutual_info", "anova_f", "rfe"]
    stability_results = {}
    
    for method in methods:
        print(f"\nEvaluating stability for method: {method.upper()} across {n_seeds} seeds...")
        rankings = []
        for s in range(n_seeds):
            seed = 42 + s * 17
            ranked, _ = compute_feature_ranking(X_train, y_train, method=method, random_state=seed, n_repeats=15)
            rankings.append(ranked)
            
        stab_top5 = evaluate_ranking_stability(rankings, top_k=5)
        stab_top10 = evaluate_ranking_stability(rankings, top_k=10)
        
        freq_table_top10 = []
        for idx, freq in sorted(stab_top10["topk_frequencies"].items(), key=lambda item: -item[1]):
            freq_table_top10.append({
                "feature_index": int(idx),
                "feature_name": f_names[idx],
                "frequency": float(freq)
            })
            
        stability_results[method] = {
            "mean_spearman_rho": stab_top10["mean_spearman_rho"],
            "std_spearman_rho": stab_top10["std_spearman_rho"],
            "top5_jaccard_mean": stab_top5["mean_topk_jaccard"],
            "top5_jaccard_std": stab_top5["std_topk_jaccard"],
            "top10_jaccard_mean": stab_top10["mean_topk_jaccard"],
            "top10_jaccard_std": stab_top10["std_topk_jaccard"],
            "top10_feature_frequencies": freq_table_top10
        }
        
        print(f"  Spearman rho: {stab_top10['mean_spearman_rho']:.4f} +/- {stab_top10['std_spearman_rho']:.4f}")
        print(f"  Top-5 Jaccard: {stab_top5['mean_topk_jaccard']:.4f} +/- {stab_top5['std_topk_jaccard']:.4f}")
        print(f"  Top-10 Jaccard: {stab_top10['mean_topk_jaccard']:.4f} +/- {stab_top10['std_topk_jaccard']:.4f}")
        print("  Top 5 most frequent features in Top-10:")
        for entry in freq_table_top10[:5]:
            print(f"    - {entry['feature_name']}: {entry['frequency']*100:.1f}%")
            
    with open(os.path.join(RESULTS_DIR, "ranking_stability.json"), "w") as f:
        json.dump(stability_results, f, indent=2)
        
    return stability_results

def run_ranking_sensitivity_to_classifier(n_seeds=5):
    print("\n" + "=" * 70)
    print("STEP 2: Sensitivity of IBIP Classifier to Ranking Methods (WDBC)")
    print("=" * 70)
    
    X, y, f_names = load_biomedical_dataset("wdbc")
    methods = ["xgboost", "random_forest", "mutual_info", "anova_f", "rfe"]
    
    results = {}
    
    for method in methods:
        print(f"\nEvaluating QIVC (IBIP CNOT-Star) using {method.upper()} ranking...")
        accs, f1s, aucs, recs, precs = [], [], [], [], []
        
        for s in range(n_seeds):
            seed = 42 + s * 10
            X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=seed)
            ranked, _ = compute_feature_ranking(X_train, y_train, method=method, random_state=seed, n_repeats=15)
            qubit_idx = get_feature_allocation(30, 3, method="ibip", ranked_indices=ranked)
            
            clf = QuantumInspiredClassifier(
                n_qubits=3,
                topology="cnot_star",
                feature_indices=qubit_idx,
                lr=0.01,
                lam=0.5,
                seed=seed
            )
            clf.fit(X_train, y_train, epochs=50, verbose=False)
            probs = clf.predict_proba(X_test)
            preds = clf.predict(X_test, threshold=0.5)
            
            m = compute_classification_metrics(y_test, preds, probs)
            accs.append(m["accuracy"])
            f1s.append(m["f1"])
            aucs.append(m["roc_auc"])
            recs.append(m["recall"])
            precs.append(m["precision"])
            
        results[method] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs)),
            "f1_mean": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "recall_mean": float(np.mean(recs)),
            "recall_std": float(np.std(recs)),
            "precision_mean": float(np.mean(precs)),
            "precision_std": float(np.std(precs))
        }
        print(f"  {method:15s} -> Acc: {np.mean(accs):.2f}% +/- {np.std(accs):.2f}% | AUC: {np.mean(aucs):.4f} | F1: {np.mean(f1s):.4f}")
        
    with open(os.path.join(RESULTS_DIR, "ranking_sensitivity_classifier.json"), "w") as f:
        json.dump(results, f, indent=2)
        
    return results

if __name__ == "__main__":
    run_ranking_stability_analysis(n_seeds=10)
    run_ranking_sensitivity_to_classifier(n_seeds=5)
