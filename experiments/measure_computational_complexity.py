"""
Experiments for Reviewer Comments 5 & 10:
Measures computational complexity, parameter/stored-scalar counts, single-thread training runtime,
and per-sample inference latency across ALL evaluated models on WDBC (split seed 42):
  - QIVC 2-Qubit (CNOT)
  - QIVC 3-Qubit (CNOT-Star)
  - Logistic Regression (C=1.0)
  - Ridge Classifier (alpha=1.0)
  - SVM (Linear, C=1.0)
  - SVM (RBF, C=1.0)
  - Random Forest (100 trees, max_depth=5)
  - XGBoost (100 trees, max_depth=3, lr=0.1)
"""

import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import get_feature_allocation
from src.models import QuantumInspiredClassifier

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "complexity")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _measure_inference_latency(fn, X_test, n_repeats=10):
    latencies = []
    n_test = len(X_test)
    # Warm-up
    _ = fn(X_test[0:1])
    for _ in range(n_repeats):
        for i in range(min(100, n_test)):
            t0 = time.perf_counter()
            _ = fn(X_test[i:i + 1])
            latencies.append((time.perf_counter() - t0) * 1e6)
    return float(np.mean(latencies)), float(np.std(latencies, ddof=1))


def benchmark_models():
    print("=" * 85, flush=True)
    print("MEASURING COMPUTATIONAL COMPLEXITY, PARAMETER COUNTS & INFERENCE LATENCY (WDBC Seed 42)", flush=True)
    print("=" * 85, flush=True)

    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)
    n_features = X_train.shape[1]

    models_dict = {}

    # 1. QIVC 2-Qubit (CNOT, 15-15 allocation)
    q2 = get_feature_allocation(30, 2, "sequential")
    clf_q2 = QuantumInspiredClassifier(
        n_qubits=2, topology="cnot01", feature_indices=q2, lr=0.01, lam=0.5, grad_mode="exact", seed=42
    )
    t0 = time.perf_counter()
    clf_q2.fit(X_train, y_train, epochs=50)
    t_q2 = time.perf_counter() - t0
    lat_q2_m, lat_q2_s = _measure_inference_latency(clf_q2.predict_proba, X_test)
    p_q2 = sum(len(w) for w in clf_q2.W) + len(clf_q2.enc) + len(clf_q2.var) + len(clf_q2.beta) + 1
    models_dict["QIVC 2-Qubit (CNOT)"] = {
        "architecture_type": "Quantum-Inspired VQC (2-Qubit)",
        "trainable_parameters": int(p_q2),
        "training_time_sec": round(t_q2, 3),
        "train_time_per_epoch_ms": round((t_q2 / 50.0) * 1000, 2),
        "inference_latency_mean_us": round(lat_q2_m, 2),
        "inference_latency_std_us": round(lat_q2_s, 2),
        "asymptotic_time_complexity": "O(E * N * (D + n * 2^n))",
        "asymptotic_inference_complexity": "O(D + n * 2^n)"
    }

    # 2. QIVC 3-Qubit (CNOT-Star, 10-10-10 allocation)
    q3 = get_feature_allocation(30, 3, "sequential")
    clf_q3 = QuantumInspiredClassifier(
        n_qubits=3, topology="cnot_star", feature_indices=q3, lr=0.01, lam=0.5, grad_mode="exact", seed=42
    )
    t0 = time.perf_counter()
    clf_q3.fit(X_train, y_train, epochs=50)
    t_q3 = time.perf_counter() - t0
    lat_q3_m, lat_q3_s = _measure_inference_latency(clf_q3.predict_proba, X_test)
    p_q3 = sum(len(w) for w in clf_q3.W) + len(clf_q3.enc) + len(clf_q3.var) + len(clf_q3.beta) + 1
    models_dict["QIVC 3-Qubit (CNOT-Star)"] = {
        "architecture_type": "Quantum-Inspired VQC (3-Qubit)",
        "trainable_parameters": int(p_q3),
        "training_time_sec": round(t_q3, 3),
        "train_time_per_epoch_ms": round((t_q3 / 50.0) * 1000, 2),
        "inference_latency_mean_us": round(lat_q3_m, 2),
        "inference_latency_std_us": round(lat_q3_s, 2),
        "asymptotic_time_complexity": "O(E * N * (D + n * 2^n))",
        "asymptotic_inference_complexity": "O(D + n * 2^n)"
    }

    # 3. Logistic Regression (C=1.0)
    clf_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    t0 = time.perf_counter()
    clf_lr.fit(X_train, y_train)
    t_lr = time.perf_counter() - t0
    lat_lr_m, lat_lr_s = _measure_inference_latency(clf_lr.predict_proba, X_test)
    models_dict["Logistic Regression"] = {
        "architecture_type": "Linear Probabilistic Classifier",
        "trainable_parameters": int(n_features + 1),
        "training_time_sec": round(t_lr, 4),
        "train_time_per_epoch_ms": round((t_lr / max(int(clf_lr.n_iter_[0]), 1)) * 1000, 3),
        "inference_latency_mean_us": round(lat_lr_m, 2),
        "inference_latency_std_us": round(lat_lr_s, 2),
        "asymptotic_time_complexity": "O(I * N * D)",
        "asymptotic_inference_complexity": "O(D)"
    }

    # 4. Ridge Classifier (alpha=1.0)
    clf_ridge = RidgeClassifier(alpha=1.0, random_state=42)
    t0 = time.perf_counter()
    clf_ridge.fit(X_train, y_train)
    t_ridge = time.perf_counter() - t0
    lat_ri_m, lat_ri_s = _measure_inference_latency(clf_ridge.decision_function, X_test)
    models_dict["Ridge Classifier"] = {
        "architecture_type": "Linear Regularized Classifier",
        "trainable_parameters": int(n_features + 1),
        "training_time_sec": round(t_ridge, 4),
        "train_time_per_epoch_ms": round(t_ridge * 1000, 3),
        "inference_latency_mean_us": round(lat_ri_m, 2),
        "inference_latency_std_us": round(lat_ri_s, 2),
        "asymptotic_time_complexity": "O(N * D^2 + D^3)",
        "asymptotic_inference_complexity": "O(D)"
    }

    # 5. SVM (Linear, C=1.0) - primal inference uses D+1 weights; dual representation stores N_sv vectors
    clf_svml = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    t0 = time.perf_counter()
    clf_svml.fit(X_train, y_train)
    t_svml = time.perf_counter() - t0
    lat_sl_m, lat_sl_s = _measure_inference_latency(clf_svml.predict_proba, X_test)
    models_dict["SVM (Linear)"] = {
        "architecture_type": "Linear Margin Classifier",
        "trainable_parameters": int(n_features + 1),
        "training_time_sec": round(t_svml, 4),
        "train_time_per_epoch_ms": round(t_svml * 1000, 2),
        "inference_latency_mean_us": round(lat_sl_m, 2),
        "inference_latency_std_us": round(lat_sl_s, 2),
        "asymptotic_time_complexity": "O(N^2 * D + N^3)",
        "asymptotic_inference_complexity": "O(D)"
    }

    # 6. SVM (RBF, C=1.0)
    clf_svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    t0 = time.perf_counter()
    clf_svm.fit(X_train, y_train)
    t_svm = time.perf_counter() - t0
    lat_svm_m, lat_svm_s = _measure_inference_latency(clf_svm.predict_proba, X_test)
    n_sv = len(clf_svm.support_vectors_)
    n_params_svm = int(n_sv * n_features + n_sv + 1)
    models_dict["SVM (RBF)"] = {
        "architecture_type": "Kernel Margin Classifier",
        "trainable_parameters": n_params_svm,
        "n_support_vectors": int(n_sv),
        "training_time_sec": round(t_svm, 4),
        "train_time_per_epoch_ms": round(t_svm * 1000, 2),
        "inference_latency_mean_us": round(lat_svm_m, 2),
        "inference_latency_std_us": round(lat_svm_s, 2),
        "asymptotic_time_complexity": "O(N^2 * D + N^3)",
        "asymptotic_inference_complexity": "O(N_sv * D)"
    }

    # 7. Random Forest (100 trees, max_depth=5, single-threaded for fair runtime)
    clf_rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1)
    t0 = time.perf_counter()
    clf_rf.fit(X_train, y_train)
    t_rf = time.perf_counter() - t0
    lat_rf_m, lat_rf_s = _measure_inference_latency(clf_rf.predict_proba, X_test)
    n_nodes_rf = int(sum(est.tree_.node_count for est in clf_rf.estimators_))
    models_dict["Random Forest"] = {
        "architecture_type": "Bagged Decision Trees",
        "trainable_parameters": n_nodes_rf,
        "training_time_sec": round(t_rf, 4),
        "train_time_per_epoch_ms": round((t_rf / 100.0) * 1000, 2),
        "inference_latency_mean_us": round(lat_rf_m, 2),
        "inference_latency_std_us": round(lat_rf_s, 2),
        "asymptotic_time_complexity": "O(T * N * d_max * D * log N)",
        "asymptotic_inference_complexity": "O(T * d_max)"
    }

    # 8. XGBoost (100 trees, max_depth=3, lr=0.1, single-threaded)
    clf_xgb = xgb.XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=42, n_jobs=1
    )
    t0 = time.perf_counter()
    clf_xgb.fit(X_train, y_train)
    t_xgb = time.perf_counter() - t0
    lat_xgb_m, lat_xgb_s = _measure_inference_latency(clf_xgb.predict_proba, X_test)
    n_nodes_xgb = int(len(clf_xgb.get_booster().trees_to_dataframe()))
    models_dict["XGBoost"] = {
        "architecture_type": "Gradient Boosted Trees",
        "trainable_parameters": n_nodes_xgb,
        "training_time_sec": round(t_xgb, 4),
        "train_time_per_epoch_ms": round((t_xgb / 100.0) * 1000, 2),
        "inference_latency_mean_us": round(lat_xgb_m, 2),
        "inference_latency_std_us": round(lat_xgb_s, 2),
        "asymptotic_time_complexity": "O(T * N * d_max * D)",
        "asymptotic_inference_complexity": "O(T * d_max)"
    }

    df_metrics = pd.DataFrame.from_dict(models_dict, orient="index")
    print("\n--- Computational Complexity Summary ---", flush=True)
    print(df_metrics[["architecture_type", "trainable_parameters", "training_time_sec", "inference_latency_mean_us", "asymptotic_inference_complexity"]].to_string(), flush=True)

    df_metrics.to_csv(os.path.join(RESULTS_DIR, "computational_complexity_summary.csv"))
    with open(os.path.join(RESULTS_DIR, "computational_complexity_summary.json"), "w") as f:
        json.dump(models_dict, f, indent=2)
    return models_dict


if __name__ == "__main__":
    benchmark_models()
