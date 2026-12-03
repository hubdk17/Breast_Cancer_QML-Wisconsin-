"""
Feature ranking and partition module for Quantum-Inspired Variational Classifiers.
Supports 4 Comprehensive Allocation Strategies for Ablation Analysis:
1. 'sequential': Contiguous block partitioning based on dataset column order.
2. 'random': Random distribution of features across qubits.
3. 'importance_blocked': Importance-based allocation WITHOUT interleaving
   (Top-ranked features concentrated in Q0, mid in Q1, bottom in Q2).
4. 'ibip': Importance-Balanced Interleaved Projection (cyclical round-robin allocation).

Handles arbitrary number of features D and qubit registers n (with robust support for
uneven divisibility, e.g. 13 features across 3 qubits -> 5, 4, 4).
"""

import numpy as np
try:
    import xgboost as xgb
except ImportError:  # XGBoost is needed only for the XGBoost rankers
    xgb = None
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def compute_oof_xgboost_permutation_ranking(X_train, y_train, n_splits=5, random_state=42, n_repeats=20):
    """
    Computes permutation importance using out-of-fold (OOF) validation partitions strictly
    within the training data, ensuring zero train-set overfitting bias and deterministic execution.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_features = X_train.shape[1]
    fold_importances = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val, y_val = X_train[val_idx], y_train[val_idx]

        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state + fold,
            n_jobs=1
        )
        model.fit(X_tr, y_tr)

        perm = permutation_importance(
            model,
            X_val,
            y_val,
            n_repeats=n_repeats,
            random_state=random_state + fold,
            n_jobs=1
        )
        fold_importances.append(perm.importances_mean)

    mean_importances = np.mean(fold_importances, axis=0)
    std_importances = np.std(fold_importances, axis=0)
    ranked_indices = np.argsort(-mean_importances, kind="mergesort")
    return ranked_indices, mean_importances, std_importances

def compute_xgboost_permutation_ranking(X_train, y_train, random_state=42, n_repeats=20, use_oof=True):
    """
    Fits XGBoost and computes permutation importance. Defaults to out-of-fold validation.
    """
    if use_oof:
        return compute_oof_xgboost_permutation_ranking(X_train, y_train, random_state=random_state, n_repeats=n_repeats)
        
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1
    )
    xgb_model.fit(X_train, y_train)
    
    perm = permutation_importance(
        xgb_model,
        X_train,
        y_train,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1
    )
    
    ranked_indices = np.argsort(-perm.importances_mean, kind="mergesort")
    return ranked_indices, perm.importances_mean, perm.importances_std

def compute_grouped_oof_permutation_ranking(X_train, y_train, n_splits=5, random_state=42, n_repeats=20,
                                            corr_threshold=0.8):
    """
    Grouped (cluster-wise) out-of-fold permutation importance, for correlated features.

    1. Features are clustered on the training partition by average-linkage hierarchical
       clustering of the distance 1 - |Spearman rho|, cut at 1 - corr_threshold, so features
       in a cluster have an average |rho| of at least corr_threshold with one another.
    2. Inside each training partition, a Random Forest (100 trees, depth 5) is fitted on four
       stratified inner folds; on the held-out inner fold each cluster is permuted jointly
       (one row permutation applied to all of its columns, n_repeats times) and the drop in
       accuracy is recorded. Every feature is also permuted on its own. Results are averaged
       over the inner folds.
    3. Clusters are ordered by grouped importance; features inside a cluster by their own
       importance (stable sort, ties by column index).

    Returns ranked_indices, per-feature scores (the grouped importance of the feature's
    cluster) and the cluster label of every feature.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    D = X_train.shape[1]
    rho = np.abs(spearmanr(X_train).correlation)
    dist = np.clip(1.0 - rho, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1.0 - corr_threshold, criterion="distance")
    clusters = [np.where(labels == c)[0] for c in np.unique(labels)]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rng = np.random.RandomState(random_state)
    g_imp = np.zeros(len(clusters))
    f_imp = np.zeros(D)
    for tr, va in skf.split(X_train, y_train):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_state, n_jobs=1)
        rf.fit(X_train[tr], y_train[tr])
        Xv, yv = X_train[va], y_train[va]
        base = np.mean(rf.predict(Xv) == yv)
        for ci, cols in enumerate(clusters):
            drops = []
            for _ in range(n_repeats):
                Xp = Xv.copy()
                Xp[:, cols] = Xv[rng.permutation(len(yv))][:, cols]
                drops.append(base - np.mean(rf.predict(Xp) == yv))
            g_imp[ci] += np.mean(drops) / n_splits
        for j in range(D):
            drops = []
            for _ in range(n_repeats):
                Xp = Xv.copy()
                Xp[:, j] = Xv[rng.permutation(len(yv)), j]
                drops.append(base - np.mean(rf.predict(Xp) == yv))
            f_imp[j] += np.mean(drops) / n_splits
    order_c = np.argsort(-g_imp, kind="mergesort")
    ranked = []
    for ci in order_c:
        cols = clusters[ci]
        ranked.extend(cols[np.argsort(-f_imp[cols], kind="mergesort")].tolist())
    scores = np.zeros(D)
    for ci, cols in enumerate(clusters):
        scores[cols] = g_imp[ci]
    return np.asarray(ranked, dtype=int), scores, labels


def compute_conditional_oof_permutation_ranking(X_train, y_train, n_splits=5, random_state=42, n_repeats=20,
                                                corr_threshold=0.8, n_strata=5):
    """
    Conditional out-of-fold permutation importance (in the spirit of Strobl et al., 2008).

    Feature j is permuted only within strata of the features it is strongly correlated with,
    so that the permuted values stay compatible with the correlated features and the
    importance measures what j adds beyond them. The conditioning set of j is the rest of its
    correlation cluster (same clustering as compute_grouped_oof_permutation_ranking). Strata are
    formed on the held-out inner fold by k-means (n_strata clusters, fixed seed) on the
    standardized conditioning features; features without correlated partners are permuted
    unconditionally. Learner, inner folds and repeats as in the grouped measure.
    Returns ranked_indices and per-feature conditional importances.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from scipy.stats import spearmanr
    from sklearn.cluster import KMeans

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    D = X_train.shape[1]
    rho = np.abs(spearmanr(X_train).correlation)
    dist = np.clip(1.0 - rho, 0.0, None)
    np.fill_diagonal(dist, 0.0)
    labels = fcluster(linkage(squareform(dist, checks=False), method="average"),
                      t=1.0 - corr_threshold, criterion="distance")
    cond = [np.where((labels == labels[j]) & (np.arange(D) != j))[0] for j in range(D)]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rng = np.random.RandomState(random_state)
    imp = np.zeros(D)
    for tr, va in skf.split(X_train, y_train):
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_state, n_jobs=1)
        rf.fit(X_train[tr], y_train[tr])
        Xv, yv = X_train[va], y_train[va]
        base = np.mean(rf.predict(Xv) == yv)
        for j in range(D):
            if len(cond[j]):
                strata = KMeans(n_clusters=min(n_strata, len(yv)), n_init=10,
                                random_state=random_state).fit_predict(Xv[:, cond[j]])
            else:
                strata = np.zeros(len(yv), dtype=int)
            groups = [np.where(strata == g)[0] for g in np.unique(strata)]
            drops = []
            for _ in range(n_repeats):
                Xp = Xv.copy()
                for idx in groups:
                    Xp[idx, j] = Xv[idx[rng.permutation(len(idx))], j]
                drops.append(base - np.mean(rf.predict(Xp) == yv))
            imp[j] += np.mean(drops) / n_splits
    ranked = np.argsort(-imp, kind="mergesort")
    return ranked, imp


def compute_feature_ranking(X_train, y_train, method="xgboost", random_state=42, n_repeats=20):
    """
    Computes feature importance ranking using various statistical and ML criteria.
    
    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (np.ndarray): Training labels.
        method (str): 'xgboost', 'xgboost_in_sample', 'random_forest', 'mutual_info', 'anova_f', 'rfe'.
        random_state (int): Seed for stochastic methods.
        n_repeats (int): Number of permutations for permutation importance.
        
    Returns:
        ranked_indices (np.ndarray): Feature indices in descending order of importance.
        scores (np.ndarray): Computed importance/relevance scores for each feature.
    """
    method = method.lower()
    if method in ["xgboost", "xgb", "xgboost_oof"]:
        ranked, scores, _ = compute_oof_xgboost_permutation_ranking(X_train, y_train, random_state=random_state, n_repeats=n_repeats)
        return ranked, scores
    elif method in ["xgboost_in_sample", "xgb_insample"]:
        ranked, scores, _ = compute_xgboost_permutation_ranking(X_train, y_train, random_state=random_state, n_repeats=n_repeats, use_oof=False)
        return ranked, scores
    elif method == "conditional_rf":
        return compute_conditional_oof_permutation_ranking(X_train, y_train, random_state=random_state,
                                                           n_repeats=n_repeats)
    elif method == "grouped_rf":
        ranked, scores, _ = compute_grouped_oof_permutation_ranking(X_train, y_train, random_state=random_state,
                                                                     n_repeats=n_repeats)
        return ranked, scores
    elif method in ["random_forest", "rf"]:
        rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=random_state, n_jobs=1)
        rf.fit(X_train, y_train)
        perm = permutation_importance(rf, X_train, y_train, n_repeats=n_repeats, random_state=random_state, n_jobs=1)
        scores = perm.importances_mean
        ranked = np.argsort(-scores, kind="mergesort")
        return ranked, scores
    elif method in ["mutual_info", "mi"]:
        scores = mutual_info_classif(X_train, y_train, random_state=random_state)
        ranked = np.argsort(-scores, kind="mergesort")
        return ranked, scores
    elif method in ["anova_f", "f_test", "anova"]:
        f_vals, _ = f_classif(X_train, y_train)
        f_vals = np.nan_to_num(f_vals, nan=0.0)
        ranked = np.argsort(-f_vals, kind="mergesort")
        return ranked, f_vals
    elif method in ["rfe", "recursive_feature_elimination"]:
        estimator = LogisticRegression(max_iter=1000, random_state=random_state)
        rfe = RFE(estimator=estimator, n_features_to_select=1, step=1)
        rfe.fit(X_train, y_train)
        # rfe.ranking_: 1 is best, D is worst
        scores = -rfe.ranking_.astype(float)
        ranked = np.argsort(-scores, kind="mergesort")
        return ranked, scores
    else:
        raise ValueError(f"Unknown ranking method: '{method}'. Supported: 'xgboost', 'random_forest', 'mutual_info', 'anova_f', 'rfe'")

def evaluate_ranking_stability(rankings_list, top_k=10):
    """
    Evaluates stability of rankings across multiple random seeds/folds:
    - Pairwise Spearman rank correlation rho (computed on inverted rank vectors rank[f])
    - Pairwise Jaccard similarity of top-k feature sets
    - Top-k frequency distribution and mean rank per feature
    """
    M = len(rankings_list)
    spearman_cors = []
    jaccards = []

    # Convert descending feature-index permutations to 1-based rank vectors by feature index
    rank_vectors = [np.argsort(np.asarray(r)) + 1 for r in rankings_list]

    for i in range(M):
        for j in range(i + 1, M):
            rho, _ = spearmanr(rank_vectors[i], rank_vectors[j])
            spearman_cors.append(0.0 if np.isnan(rho) else float(rho))

            set_i = set(rankings_list[i][:top_k])
            set_j = set(rankings_list[j][:top_k])
            jaccard = len(set_i & set_j) / len(set_i | set_j)
            jaccards.append(jaccard)

    # Frequency counts of features appearing in top-k and mean 1-based rank per feature
    all_top_k = [f for r in rankings_list for f in r[:top_k]]
    unique, counts = np.unique(all_top_k, return_counts=True)
    freqs = {int(u): float(c / M) for u, c in zip(unique, counts)}
    mean_ranks = np.mean(np.vstack(rank_vectors), axis=0)

    return {
        "mean_spearman_rho": float(np.mean(spearman_cors)) if spearman_cors else 1.0,
        "std_spearman_rho": float(np.std(spearman_cors, ddof=1)) if len(spearman_cors) > 1 else 0.0,
        "mean_topk_jaccard": float(np.mean(jaccards)) if jaccards else 1.0,
        "std_topk_jaccard": float(np.std(jaccards, ddof=1)) if len(jaccards) > 1 else 0.0,
        "topk_frequencies": freqs,
        "mean_ranks": {int(idx): float(mr) for idx, mr in enumerate(mean_ranks)}
    }

def get_feature_allocation(n_features=30, n_qubits=3, method="ibip", ranked_indices=None, seed=42):
    """
    Allocates features to qubits using one of the four ablation strategies.
    
    Parameters:
        n_features (int): Total number of features (e.g., 30 for WDBC, 22 for Parkinsons, 13 for Heart Disease).
        n_qubits (int): Number of qubits (e.g., 2 or 3).
        method (str): 'ibip', 'sequential', 'random', or 'importance_blocked'.
        ranked_indices (np.ndarray): Feature indices ranked by descending importance (required for IBIP and importance_blocked).
        seed (int): Random seed for 'random' allocation.
        
    Returns:
        qubit_indices (list of np.ndarray): List of length n_qubits containing feature indices assigned to each register.
    """
    method = method.lower()
    
    # Calculate partition block sizes (distributing remainder across first registers)
    base_size = n_features // n_qubits
    rem = n_features % n_qubits
    sizes = [base_size + (1 if q < rem else 0) for q in range(n_qubits)]
    
    if method == "ibip":
        if ranked_indices is None:
            raise ValueError("ranked_indices must be provided for IBIP allocation.")
        # Interleaved round-robin distribution:
        # Qubit q gets ranked_indices[q::n_qubits]
        qubit_indices = [ranked_indices[q::n_qubits] for q in range(n_qubits)]
        
    elif method == "sequential":
        # Contiguous block partitioning based on original column ordering
        qubit_indices = []
        start = 0
        for sz in sizes:
            qubit_indices.append(np.arange(start, start + sz))
            start += sz
            
    elif method in ["importance_blocked", "importance_no_interleave", "concentrated"]:
        if ranked_indices is None:
            raise ValueError("ranked_indices must be provided for importance_blocked allocation.")
        # Packs top features into Qubit 0, next into Qubit 1, least important into Qubit 2
        qubit_indices = []
        start = 0
        for sz in sizes:
            qubit_indices.append(ranked_indices[start:start + sz])
            start += sz
            
    elif method == "random":
        # Random distribution of features across qubits
        rng = np.random.RandomState(seed)
        shuffled = rng.permutation(n_features)
        qubit_indices = []
        start = 0
        for sz in sizes:
            qubit_indices.append(np.sort(shuffled[start:start + sz]))
            start += sz
            
    else:
        raise ValueError(f"Unknown allocation method: '{method}'. Supported: 'ibip', 'sequential', 'random', 'importance_blocked'")
        
    return qubit_indices
