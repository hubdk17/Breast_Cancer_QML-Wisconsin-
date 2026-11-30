"""
Experiments for Reviewer Comment 4:
Strong statistical framework on WDBC (positive_label = 0 for Malignant):
1. Paired Out-of-Fold (OOF) sample-level predictions across all N=569 WDBC patients
   for Sequential, IBIP (deterministic OOF XGBoost ranking), and Importance-Blocked
   (3-qubit CNOT-Star, exact expectation-level PSR gradients).
   - McNemar's test on paired sample classifications (discordant errors).
   - Paired Wilcoxon signed-rank test on sample-level Brier scores (reporting means & direction).
2. Dietterich 5x2cv paired t-test (parallelized across 5 replications x 2 folds) for:
   - IBIP vs Sequential
   - IBIP vs Importance-Blocked
"""

import os
import sys
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.stats as stats
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from src.dataset import load_biomedical_dataset
from src.ranking import compute_feature_ranking, get_feature_allocation
from src.models import QuantumInspiredClassifier
from src.evaluation import (
    compute_classification_metrics, compute_mcnemar_test, compute_dietterich_5x2cv
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "statistical_rigor")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _oof_fold_worker(fold_info):
    fold, train_idx, test_idx, X_tr_raw, y_tr, X_te_raw, y_te = fold_info
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    # 1. Sequential Allocation
    q_seq = get_feature_allocation(30, 3, method="sequential")
    clf_seq = QuantumInspiredClassifier(
        n_qubits=3, topology="cnot_star", feature_indices=q_seq,
        lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=42 + fold
    )
    clf_seq.fit(X_tr, y_tr, epochs=50, verbose=False)
    p_seq = clf_seq.predict_proba(X_te)
    pred_seq = (p_seq >= 0.5).astype(int)

    # 2. Deterministic OOF permutation ranking within training fold
    ranked, _ = compute_feature_ranking(X_tr, y_tr, method="xgboost", random_state=42 + fold, n_repeats=15)

    # 3. IBIP Allocation
    q_ibip = get_feature_allocation(30, 3, method="ibip", ranked_indices=ranked)
    clf_ibip = QuantumInspiredClassifier(
        n_qubits=3, topology="cnot_star", feature_indices=q_ibip,
        lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=42 + fold
    )
    clf_ibip.fit(X_tr, y_tr, epochs=50, verbose=False)
    p_ibip = clf_ibip.predict_proba(X_te)
    pred_ibip = (p_ibip >= 0.5).astype(int)

    # 4. Importance-Blocked Allocation
    q_blk = get_feature_allocation(30, 3, method="importance_blocked", ranked_indices=ranked)
    clf_blk = QuantumInspiredClassifier(
        n_qubits=3, topology="cnot_star", feature_indices=q_blk,
        lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=42 + fold
    )
    clf_blk.fit(X_tr, y_tr, epochs=50, verbose=False)
    p_blk = clf_blk.predict_proba(X_te)
    pred_blk = (p_blk >= 0.5).astype(int)

    return {
        "fold": fold,
        "test_idx": test_idx,
        "p_seq": p_seq, "pred_seq": pred_seq,
        "p_ibip": p_ibip, "pred_ibip": pred_ibip,
        "p_blk": p_blk, "pred_blk": pred_blk
    }


def run_paired_oof_evaluation(max_workers=5):
    print("=" * 75, flush=True)
    print("RUNNING PAIRED OUT-OF-FOLD (OOF) EVALUATION (N=569 WDBC, Malignant=Pos)", flush=True)
    print("=" * 75, flush=True)

    X, y, _ = load_biomedical_dataset("wdbc")
    n_samples = len(y)

    oof_preds = {k: np.zeros(n_samples, dtype=int) for k in ["ibip", "seq", "blocked"]}
    oof_probs = {k: np.zeros(n_samples, dtype=float) for k in ["ibip", "seq", "blocked"]}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_tasks = [
        (fold, tr_idx, te_idx, X[tr_idx], y[tr_idx], X[te_idx], y[te_idx])
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y))
    ]

    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_oof_fold_worker, fold_tasks):
            idx = res["test_idx"]
            oof_probs["seq"][idx] = res["p_seq"]
            oof_preds["seq"][idx] = res["pred_seq"]
            oof_probs["ibip"][idx] = res["p_ibip"]
            oof_preds["ibip"][idx] = res["pred_ibip"]
            oof_probs["blocked"][idx] = res["p_blk"]
            oof_preds["blocked"][idx] = res["pred_blk"]
            print(f"  Completed OOF Fold {res['fold'] + 1}/5", flush=True)

    # All metrics strictly with positive_label=0 (Malignant)
    m_ibip = compute_classification_metrics(y, oof_preds["ibip"], oof_probs["ibip"], positive_label=0)
    m_seq = compute_classification_metrics(y, oof_preds["seq"], oof_probs["seq"], positive_label=0)
    m_blk = compute_classification_metrics(y, oof_preds["blocked"], oof_probs["blocked"], positive_label=0)

    # McNemar paired tests
    mc_ibip_seq = compute_mcnemar_test(y, oof_preds["ibip"], oof_preds["seq"])
    mc_ibip_blk = compute_mcnemar_test(y, oof_preds["ibip"], oof_preds["blocked"])

    # Per-sample Brier scores (probabilities are invariant to positive_label flipping because (1-p - (1-y))^2 == (p-y)^2)
    brier_ibip = (oof_probs["ibip"] - y) ** 2
    brier_seq = (oof_probs["seq"] - y) ** 2
    brier_blk = (oof_probs["blocked"] - y) ** 2

    w_ibip_seq = stats.wilcoxon(brier_ibip, brier_seq, zero_method="wilcox")
    w_ibip_blk = stats.wilcoxon(brier_ibip, brier_blk, zero_method="wilcox")

    for name, m in [("IBIP", m_ibip), ("Sequential", m_seq), ("Importance-Blocked", m_blk)]:
        print(
            f"{name:18s}: Acc={m['accuracy']:.2f}% | Sens(Mal)={m['sensitivity']:.2f}% | "
            f"Spec(Ben)={m['specificity']:.2f}% | AUC={m['roc_auc']:.4f} | Brier={m['brier']:.4f} | CM={m['confusion_matrix']}",
            flush=True
        )
    print(f"McNemar (IBIP vs Seq)    : both_corr={mc_ibip_seq['n_both_correct']}, ibip_only={mc_ibip_seq['n_a_only']}, seq_only={mc_ibip_seq['n_b_only']}, both_wrong={mc_ibip_seq['n_both_wrong']}, p={mc_ibip_seq['p_value']:.4f}", flush=True)
    print(f"Wilcoxon Brier (IBIP-Seq): diff={np.mean(brier_ibip)-np.mean(brier_seq):+.4f}, W={w_ibip_seq.statistic:.1f}, p={w_ibip_seq.pvalue:.4f}", flush=True)
    print(f"McNemar (IBIP vs Blocked): both_corr={mc_ibip_blk['n_both_correct']}, ibip_only={mc_ibip_blk['n_a_only']}, blk_only={mc_ibip_blk['n_b_only']}, both_wrong={mc_ibip_blk['n_both_wrong']}, p={mc_ibip_blk['p_value']:.4f}", flush=True)
    print(f"Wilcoxon Brier (IBIP-Blk): diff={np.mean(brier_ibip)-np.mean(brier_blk):+.4f}, W={w_ibip_blk.statistic:.1f}, p={w_ibip_blk.pvalue:.4f}", flush=True)

    res = {
        "n_samples": int(n_samples),
        "n_malignant": int(np.sum(y == 0)),
        "n_benign": int(np.sum(y == 1)),
        "positive_label": 0,
        "metrics_ibip": m_ibip,
        "metrics_sequential": m_seq,
        "metrics_blocked": m_blk,
        "mcnemar_ibip_vs_seq": mc_ibip_seq,
        "mcnemar_ibip_vs_blocked": mc_ibip_blk,
        "wilcoxon_brier_ibip_vs_seq": {
            "mean_brier_ibip": float(np.mean(brier_ibip)),
            "mean_brier_seq": float(np.mean(brier_seq)),
            "diff": float(np.mean(brier_ibip) - np.mean(brier_seq)),
            "statistic": float(w_ibip_seq.statistic),
            "p_value": float(w_ibip_seq.pvalue)
        },
        "wilcoxon_brier_ibip_vs_blocked": {
            "mean_brier_ibip": float(np.mean(brier_ibip)),
            "mean_brier_blocked": float(np.mean(brier_blk)),
            "diff": float(np.mean(brier_ibip) - np.mean(brier_blk)),
            "statistic": float(w_ibip_blk.statistic),
            "p_value": float(w_ibip_blk.pvalue)
        }
    }
    with open(os.path.join(RESULTS_DIR, "oof_paired_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


def _5x2_fold_worker(task):
    rep, fold, tr_idx, te_idx = task
    X, y, _ = load_biomedical_dataset("wdbc")
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    seed = rep * 10 + fold

    # Sequential
    q_seq = get_feature_allocation(30, 3, "sequential")
    c_seq = QuantumInspiredClassifier(
        3, "cnot_star", q_seq, lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=seed
    )
    c_seq.fit(X_tr, y_tr, epochs=50)
    acc_seq = float(np.mean(c_seq.predict(X_te) == y_te) * 100.0)

    # Ranking
    ranked, _ = compute_feature_ranking(X_tr, y_tr, "xgboost", random_state=seed, n_repeats=10)

    # IBIP
    q_ibip = get_feature_allocation(30, 3, "ibip", ranked)
    c_ibip = QuantumInspiredClassifier(
        3, "cnot_star", q_ibip, lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=seed
    )
    c_ibip.fit(X_tr, y_tr, epochs=50)
    acc_ibip = float(np.mean(c_ibip.predict(X_te) == y_te) * 100.0)

    # Importance-Blocked
    q_blk = get_feature_allocation(30, 3, "importance_blocked", ranked)
    c_blk = QuantumInspiredClassifier(
        3, "cnot_star", q_blk, lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", seed=seed
    )
    c_blk.fit(X_tr, y_tr, epochs=50)
    acc_blk = float(np.mean(c_blk.predict(X_te) == y_te) * 100.0)

    return {
        "rep": rep, "fold": fold,
        "acc_ibip": acc_ibip, "acc_seq": acc_seq, "acc_blk": acc_blk
    }


def run_dietterich_5x2cv(max_workers=8):
    print("\n" + "=" * 75, flush=True)
    print("RUNNING DIETTERICH 5x2 CROSS-VALIDATION PAIRED T-TEST (Parallel)", flush=True)
    print("=" * 75, flush=True)

    X, y, _ = load_biomedical_dataset("wdbc")
    tasks = []
    for r in range(5):
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=100 + r * 37)
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y)):
            tasks.append((r, fold, tr_idx, te_idx))

    grid = {r: {} for r in range(5)}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_5x2_fold_worker, t) for t in tasks]
        for f in as_completed(futures):
            res = f.result()
            grid[res["rep"]][res["fold"]] = res

    diffs_seq = []
    diffs_blk = []
    ibip_all, seq_all, blk_all = [], [], []
    per_rep = []

    for r in range(5):
        f0, f1 = grid[r][0], grid[r][1]
        d_seq = (f0["acc_ibip"] - f0["acc_seq"], f1["acc_ibip"] - f1["acc_seq"])
        d_blk = (f0["acc_ibip"] - f0["acc_blk"], f1["acc_ibip"] - f1["acc_blk"])
        diffs_seq.append(d_seq)
        diffs_blk.append(d_blk)
        ibip_all.extend([f0["acc_ibip"], f1["acc_ibip"]])
        seq_all.extend([f0["acc_seq"], f1["acc_seq"]])
        blk_all.extend([f0["acc_blk"], f1["acc_blk"]])
        per_rep.append({
            "rep": r + 1,
            "fold1_ibip": f0["acc_ibip"], "fold1_seq": f0["acc_seq"], "fold1_blocked": f0["acc_blk"],
            "fold2_ibip": f1["acc_ibip"], "fold2_seq": f1["acc_seq"], "fold2_blocked": f1["acc_blk"],
            "diff_seq_fold1": d_seq[0], "diff_seq_fold2": d_seq[1],
            "diff_blk_fold1": d_blk[0], "diff_blk_fold2": d_blk[1]
        })
        print(f"  Rep {r+1}: IBIP-Seq = ({d_seq[0]:+.2f}%, {d_seq[1]:+.2f}%) | IBIP-Blk = ({d_blk[0]:+.2f}%, {d_blk[1]:+.2f}%)", flush=True)

    diet_seq = compute_dietterich_5x2cv(diffs_seq)
    diet_blk = compute_dietterich_5x2cv(diffs_blk)

    print(f"\n5x2 CV Mean Acc -> IBIP: {np.mean(ibip_all):.2f}%+/-{np.std(ibip_all, ddof=1):.2f}% | Seq: {np.mean(seq_all):.2f}%+/-{np.std(seq_all, ddof=1):.2f}% | Blk: {np.mean(blk_all):.2f}%+/-{np.std(blk_all, ddof=1):.2f}%", flush=True)
    print(f"Dietterich 5x2cv (IBIP vs Seq): t = {diet_seq['t_stat']:.4f}, df = 5, p = {diet_seq['p_value']:.4f}", flush=True)
    print(f"Dietterich 5x2cv (IBIP vs Blk): t = {diet_blk['t_stat']:.4f}, df = 5, p = {diet_blk['p_value']:.4f}", flush=True)

    out = {
        "t_stat": diet_seq["t_stat"],
        "p_value": diet_seq["p_value"],
        "df": diet_seq["df"],
        "mean_ibip": float(np.mean(ibip_all)),
        "std_ibip": float(np.std(ibip_all, ddof=1)),
        "mean_seq": float(np.mean(seq_all)),
        "std_seq": float(np.std(seq_all, ddof=1)),
        "mean_blocked": float(np.mean(blk_all)),
        "std_blocked": float(np.std(blk_all, ddof=1)),
        "ibip_vs_seq": diet_seq,
        "ibip_vs_blocked": diet_blk,
        "per_repetition": per_rep
    }
    with open(os.path.join(RESULTS_DIR, "dietterich_5x2cv.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_paired_oof_evaluation()
    run_dietterich_5x2cv()
