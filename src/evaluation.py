"""
Evaluation and Statistical Analysis Module.
Implements:
1. Paired t-test, Wilcoxon signed-rank test, and Welch t-test.
2. Effect size calculation: Cohen's d_z for paired samples.
3. 95% Confidence Intervals for means and paired differences.
4. Comprehensive multi-metric clinical evaluation (Malignant positive class).
5. Publication-grade plotting for figures.
"""

import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

def compute_paired_statistics(scores_a, scores_b, name_a="IBIP", name_b="Sequential"):
    """
    Computes rigorous paired statistical tests between two matched configurations.
    
    Args:
        scores_a (list or np.ndarray): Scores of method A across matched seeds/folds.
        scores_b (list or np.ndarray): Scores of method B across matched seeds/folds.
        
    Returns:
        dict containing:
            mean_a, std_a, mean_b, std_b
            mean_diff, std_diff, ci_diff (95% CI)
            t_paired, p_paired
            wilcoxon_stat, p_wilcoxon
            cohen_d
            t_welch, p_welch (for comparison with legacy un-paired reporting)
    """
    a = np.array(scores_a, dtype=float)
    b = np.array(scores_b, dtype=float)
    n = len(a)
    
    diff = a - b
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1) if n > 1 else 0.0
    sem_diff = std_diff / np.sqrt(n) if n > 1 else 0.0
    
    # 95% Confidence Interval for paired difference
    if n > 1 and std_diff > 1e-12:
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_lower = mean_diff - t_crit * sem_diff
        ci_upper = mean_diff + t_crit * sem_diff
    else:
        ci_lower, ci_upper = mean_diff, mean_diff
        
    # Paired t-test
    if n > 1 and std_diff > 1e-12:
        t_paired, p_paired = stats.ttest_rel(a, b)
    else:
        t_paired, p_paired = 0.0, 1.0
        
    # Wilcoxon signed-rank test
    try:
        if np.all(diff == 0):
            w_stat, p_wilcoxon = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox")
            w_stat, p_wilcoxon = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, p_wilcoxon = np.nan, np.nan
        
    # Cohen's d_z for paired samples: mean_diff / std_diff
    cohen_d = (mean_diff / std_diff) if std_diff > 1e-12 else 0.0
    
    # Independent Welch's t-test (reproducing original paper's calculation)
    t_welch, p_welch = stats.ttest_ind(a, b, equal_var=False)
    
    return {
        "n": n,
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)),
        "mean_diff": float(mean_diff),
        "std_diff": float(std_diff),
        "ci_95_diff": (float(ci_lower), float(ci_upper)),
        "t_paired": float(t_paired),
        "p_paired": float(p_paired),
        "wilcoxon_stat": float(w_stat),
        "p_wilcoxon": float(p_wilcoxon),
        "cohen_d": float(cohen_d),
        "t_welch": float(t_welch),
        "p_welch": float(p_welch),
        "differences": diff.tolist()
    }

def compute_classification_metrics(y_true, y_pred, y_prob=None, positive_label=1):
    """
    Computes comprehensive clinical classification metrics with configurable positive_label.
    For WDBC, set positive_label=0 (Malignant) to match clinical screening definitions.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    if positive_label == 0:
        y_bin = (y_true == 0).astype(int)
        pred_bin = (y_pred == 0).astype(int)
        prob_bin = (1.0 - np.asarray(y_prob, dtype=float)) if y_prob is not None else None
    else:
        y_bin = (y_true == 1).astype(int)
        pred_bin = (y_pred == 1).astype(int)
        prob_bin = np.asarray(y_prob, dtype=float) if y_prob is not None else None

    acc = accuracy_score(y_bin, pred_bin) * 100.0
    prec = precision_score(y_bin, pred_bin, zero_division=0) * 100.0
    rec = recall_score(y_bin, pred_bin, zero_division=0) * 100.0
    f1 = f1_score(y_bin, pred_bin, zero_division=0) * 100.0

    tn, fp, fn, tp = confusion_matrix(y_bin, pred_bin, labels=[0, 1]).ravel()
    spec = (tn / (tn + fp)) * 100.0 if (tn + fp) > 0 else 0.0

    auc = np.nan
    brier = np.nan
    if prob_bin is not None:
        try:
            auc = roc_auc_score(y_bin, prob_bin)
        except Exception:
            auc = np.nan
        brier = float(np.mean((prob_bin - y_bin) ** 2))

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "sensitivity": float(rec),
        "specificity": float(spec),
        "f1": float(f1),
        "roc_auc": float(auc) if not np.isnan(auc) else 0.0,
        "brier": float(brier) if not np.isnan(brier) else 0.0,
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    }

def compute_mcnemar_test(y_true, y_pred_a, y_pred_b):
    """
    Performs McNemar's test with continuity correction on paired sample predictions.
    Contingency table:
      b: A correct, B incorrect
      c: A incorrect, B correct
    """
    y_true = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred_a)
    y_pred_b = np.asarray(y_pred_b)
    
    corr_a = (y_pred_a == y_true)
    corr_b = (y_pred_b == y_true)
    
    # a: both correct, d: both wrong
    n00 = np.sum(corr_a & corr_b)
    n01 = np.sum(corr_a & (~corr_b)) # A correct, B wrong
    n10 = np.sum((~corr_a) & corr_b) # A wrong, B correct
    n11 = np.sum((~corr_a) & (~corr_b))
    
    # Exact binomial test if discordant pairs < 25, else chi-square with Edwards continuity correction
    total_discordant = n01 + n10
    if total_discordant == 0:
        stat = 0.0
        p_value = 1.0
    elif total_discordant < 25:
        # Two-sided binomial test under H0: p = 0.5
        stat = float(min(n01, n10))
        p_value = float(2.0 * stats.binom.cdf(stat, total_discordant, 0.5))
        p_value = min(1.0, p_value)
    else:
        stat = float((abs(n01 - n10) - 1.0) ** 2 / total_discordant)
        p_value = float(1.0 - stats.chi2.cdf(stat, df=1))
        
    return {
        "n_both_correct": int(n00),
        "n_a_only": int(n01),
        "n_b_only": int(n10),
        "n_both_wrong": int(n11),
        "statistic": float(stat),
        "p_value": float(p_value)
    }

def compute_dietterich_5x2cv(diffs_5x2):
    """
    Dietterich's 5x2cv paired t-test.
    Args:
        diffs_5x2: list of 5 pairs (p_i1, p_i2) representing score differences in fold 1 and fold 2 of run i.
    Returns:
        dict with t_stat, p_value, df=5.
    """
    diffs = np.array(diffs_5x2) # shape (5, 2)
    p11 = diffs[0, 0]
    variances = []
    for i in range(5):
        mean_i = np.mean(diffs[i])
        s_i2 = np.sum((diffs[i] - mean_i) ** 2) # df=1 for variance of 2 numbers: (p1-p2)^2 / 2
        variances.append(s_i2)
    s2_pooled = np.mean(variances)
    if s2_pooled <= 1e-12:
        t_stat = 0.0
        p_val = 1.0
    else:
        t_stat = p11 / np.sqrt(s2_pooled)
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=5)))
    return {
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "df": 5
    }

