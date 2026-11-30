"""
Experiments for Reviewer Comment 4:
Strong statistical framework:
1. Paired Out-of-Fold (OOF) sample-level predictions across all N=569 WDBC cases.
   - McNemar's test on paired sample classifications (discordant errors).
   - Paired Wilcoxon signed-rank test on sample-level cross-entropy / Brier scores.
2. Dietterich 5x2cv paired t-test between IBIP and Sequential allocation.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold
from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import compute_feature_ranking, get_feature_allocation
from src.models import QuantumInspiredClassifier
from src.evaluation import (
    compute_classification_metrics, compute_mcnemar_test,
    compute_paired_statistics, compute_dietterich_5x2cv
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "statistical_rigor")
os.makedirs(RESULTS_DIR, exist_ok=True)

def run_paired_oof_evaluation():
    print("=" * 75)
    print("RUNNING PAIRED OUT-OF-FOLD (OOF) SAMPLE-LEVEL EVALUATION (N=569 WDBC)")
    print("=" * 75)
    
    X, y, f_names = load_biomedical_dataset("wdbc")
    n_samples = len(y)
    
    oof_preds_ibip = np.zeros(n_samples, dtype=int)
    oof_probs_ibip = np.zeros(n_samples, dtype=float)
    oof_preds_seq = np.zeros(n_samples, dtype=int)
    oof_probs_seq = np.zeros(n_samples, dtype=float)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        print(f"  Processing Fold {fold + 1}/5...")
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]
        
        # Standardize strictly on training fold
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 1. Sequential Allocation
        q_seq = get_feature_allocation(30, 3, method="sequential")
        clf_seq = QuantumInspiredClassifier(
            n_qubits=3, topology="cnot_star", feature_indices=q_seq, lr=0.01, lam=0.5, seed=42 + fold
        )
        clf_seq.fit(X_train_scaled, y_train, epochs=50, verbose=False)
        p_seq = clf_seq.predict_proba(X_test_scaled)
        pred_seq = clf_seq.predict(X_test_scaled, threshold=0.5)
        
        oof_probs_seq[test_idx] = p_seq
        oof_preds_seq[test_idx] = pred_seq
        
        # 2. IBIP Allocation (using deterministic OOF ranking on train fold)
        ranked, _ = compute_feature_ranking(X_train_scaled, y_train, method="xgboost", random_state=42 + fold, n_repeats=15)
        q_ibip = get_feature_allocation(30, 3, method="ibip", ranked_indices=ranked)
        clf_ibip = QuantumInspiredClassifier(
            n_qubits=3, topology="cnot_star", feature_indices=q_ibip, lr=0.01, lam=0.5, seed=42 + fold
        )
        clf_ibip.fit(X_train_scaled, y_train, epochs=50, verbose=False)
        p_ibip = clf_ibip.predict_proba(X_test_scaled)
        pred_ibip = clf_ibip.predict(X_test_scaled, threshold=0.5)
        
        oof_probs_ibip[test_idx] = p_ibip
        oof_preds_ibip[test_idx] = pred_ibip
        
    # Multi-metric OOF performance
    metrics_ibip = compute_classification_metrics(y, oof_preds_ibip, oof_probs_ibip)
    metrics_seq = compute_classification_metrics(y, oof_preds_seq, oof_probs_seq)
    
    # McNemar's test on paired 569 sample predictions
    mcnemar_res = compute_mcnemar_test(y, oof_preds_ibip, oof_preds_seq)
    
    # Sample-level Brier scores and log-losses
    brier_ibip = (oof_probs_ibip - y) ** 2
    brier_seq = (oof_probs_seq - y) ** 2
    wilcoxon_res = stats.wilcoxon(brier_ibip, brier_seq, zero_method="wilcox")
    
    print("\n--- Out-of-Fold (OOF) Aggregate Results ---")
    print(f"IBIP       : Acc = {metrics_ibip['accuracy']:.2f}% | AUC = {metrics_ibip['roc_auc']:.4f} | F1 = {metrics_ibip['f1']:.2f}%")
    print(f"Sequential : Acc = {metrics_seq['accuracy']:.2f}% | AUC = {metrics_seq['roc_auc']:.4f} | F1 = {metrics_seq['f1']:.2f}%")
    print("\n--- McNemar's Test on 569 Matched Predictions ---")
    print(f"Both Correct     : {mcnemar_res['n_both_correct']}")
    print(f"IBIP only correct: {mcnemar_res['n_a_only']}")
    print(f"Seq only correct : {mcnemar_res['n_b_only']}")
    print(f"Both Incorrect   : {mcnemar_res['n_both_wrong']}")
    print(f"McNemar stat     : {mcnemar_res['statistic']:.4f} (p = {mcnemar_res['p_value']:.4f})")
    print("\n--- Wilcoxon Signed-Rank Test on Sample Brier Scores ---")
    print(f"Wilcoxon stat    : {wilcoxon_res.statistic:.2f} (p = {wilcoxon_res.pvalue:.4f})")
    
    res = {
        "metrics_ibip": metrics_ibip,
        "metrics_sequential": metrics_seq,
        "mcnemar": mcnemar_res,
        "wilcoxon_brier": {
            "statistic": float(wilcoxon_res.statistic),
            "p_value": float(wilcoxon_res.pvalue)
        }
    }
    with open(os.path.join(RESULTS_DIR, "oof_paired_results.json"), "w") as f:
        json.dump(res, f, indent=2)
        
    return res

def run_dietterich_5x2cv():
    print("\n" + "=" * 75)
    print("RUNNING DIETTERICH 5x2 CROSS-VALIDATION PAIRED T-TEST")
    print("=" * 75)
    
    X, y, _ = load_biomedical_dataset("wdbc")
    diffs_5x2 = []
    
    for r in range(5):
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=100 + r * 37)
        fold_accs_ibip = []
        fold_accs_seq = []
        
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
            
            # Seq
            q_seq = get_feature_allocation(30, 3, "sequential")
            c_seq = QuantumInspiredClassifier(3, "cnot_star", q_seq, lr=0.01, lam=0.5, seed=r*10 + fold)
            c_seq.fit(X_tr, y_tr, epochs=50)
            acc_seq = np.mean(c_seq.predict(X_te) == y_te) * 100.0
            fold_accs_seq.append(acc_seq)
            
            # IBIP
            ranked, _ = compute_feature_ranking(X_tr, y_tr, "xgboost", random_state=r*10 + fold, n_repeats=10)
            q_ibip = get_feature_allocation(30, 3, "ibip", ranked)
            c_ibip = QuantumInspiredClassifier(3, "cnot_star", q_ibip, lr=0.01, lam=0.5, seed=r*10 + fold)
            c_ibip.fit(X_tr, y_tr, epochs=50)
            acc_ibip = np.mean(c_ibip.predict(X_te) == y_te) * 100.0
            fold_accs_ibip.append(acc_ibip)
            
        p1 = fold_accs_ibip[0] - fold_accs_seq[0]
        p2 = fold_accs_ibip[1] - fold_accs_seq[1]
        diffs_5x2.append((p1, p2))
        print(f"  Repetition {r+1}: Diff Fold 1 = {p1:+.2f}%, Diff Fold 2 = {p2:+.2f}%")
        
    diet_res = compute_dietterich_5x2cv(diffs_5x2)
    print("\n--- Dietterich 5x2cv Paired t-Test ---")
    print(f"t-statistic = {diet_res['t_stat']:.4f} (df = 5, p-value = {diet_res['p_value']:.4f})")
    
    with open(os.path.join(RESULTS_DIR, "dietterich_5x2cv.json"), "w") as f:
        json.dump(diet_res, f, indent=2)
        
    return diet_res

if __name__ == "__main__":
    run_paired_oof_evaluation()
    run_dietterich_5x2cv()
