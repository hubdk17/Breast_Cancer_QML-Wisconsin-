"""
Experiments for Reviewer Comment 10 & Comment 5:
Measures computational efficiency, parameter counts, runtime, and inference latency
across Quantum-Inspired Variational Classifiers and Classical Baselines (SVM, XGBoost, MLP, Ridge).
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
from sklearn.linear_model import RidgeClassifier
from sklearn.neural_network import MLPClassifier

from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import get_feature_allocation
from src.models import QuantumInspiredClassifier

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "complexity")
os.makedirs(RESULTS_DIR, exist_ok=True)

def benchmark_models():
    print("=" * 80)
    print("MEASURING COMPUTATIONAL COMPLEXITY, LATENCY, AND PARAMETER EFFICIENCY")
    print("=" * 80)
    
    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)
    n_train = len(X_train)
    n_test = len(X_test)
    n_features = X_train.shape[1]
    
    models_dict = {}
    
    # 1. QIVC (CNOT-Star, Sequential)
    q_seq = get_feature_allocation(30, 3, "sequential")
    clf_qivc = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", feature_indices=q_seq, lr=0.01, lam=0.5, seed=42)
    
    t0 = time.perf_counter()
    clf_qivc.fit(X_train, y_train, epochs=50)
    t_train_qivc = time.perf_counter() - t0
    
    # Inference latency benchmark (1000 single-sample evaluations)
    latencies_qivc = []
    for _ in range(10):
        for i in range(min(100, n_test)):
            t_start = time.perf_counter()
            _ = clf_qivc.predict_proba(X_test[i:i+1])
            latencies_qivc.append((time.perf_counter() - t_start) * 1e6) # microseconds
            
    # QIVC parameters: 30 (W) + 3 (enc) + 3 (var) + 3 (beta) + 1 (bias) = 40
    n_params_qivc = sum(len(w) for w in clf_qivc.W) + len(clf_qivc.enc) + len(clf_qivc.var) + len(clf_qivc.beta) + 1
    
    models_dict["QIVC (Proposed)"] = {
        "architecture_type": "Quantum-Inspired VQC (3-Qubit)",
        "trainable_parameters": n_params_qivc,
        "training_time_sec": round(t_train_qivc, 3),
        "train_time_per_epoch_ms": round((t_train_qivc / 50.0) * 1000, 2),
        "inference_latency_mean_us": round(float(np.mean(latencies_qivc)), 2),
        "inference_latency_std_us": round(float(np.std(latencies_qivc)), 2),
        "asymptotic_time_complexity": "O(E * N * (D + 2^n))",
        "asymptotic_inference_complexity": "O(D + 2^n)"
    }
    
    # 2. Support Vector Machine (RBF)
    clf_svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=42)
    t0 = time.perf_counter()
    clf_svm.fit(X_train, y_train)
    t_train_svm = time.perf_counter() - t0
    
    latencies_svm = []
    for _ in range(10):
        for i in range(min(100, n_test)):
            t_start = time.perf_counter()
            _ = clf_svm.predict_proba(X_test[i:i+1])
            latencies_svm.append((time.perf_counter() - t_start) * 1e6)
            
    # SVM parameter count: number of support vectors * features + dual coefficients + intercept
    n_sv = len(clf_svm.support_vectors_)
    n_params_svm = n_sv * n_features + n_sv + 1
    
    models_dict["SVM (RBF)"] = {
        "architecture_type": "Classical Kernel Machine",
        "trainable_parameters": n_params_svm,
        "training_time_sec": round(t_train_svm, 3),
        "train_time_per_epoch_ms": round(t_train_svm * 1000, 2), # analytic/convex
        "inference_latency_mean_us": round(float(np.mean(latencies_svm)), 2),
        "inference_latency_std_us": round(float(np.std(latencies_svm)), 2),
        "asymptotic_time_complexity": "O(N^2 * D + N^3)",
        "asymptotic_inference_complexity": "O(N_sv * D)"
    }
    
    # 3. XGBoost
    clf_xgb = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=1)
    t0 = time.perf_counter()
    clf_xgb.fit(X_train, y_train)
    t_train_xgb = time.perf_counter() - t0
    
    latencies_xgb = []
    for _ in range(10):
        for i in range(min(100, n_test)):
            t_start = time.perf_counter()
            _ = clf_xgb.predict_proba(X_test[i:i+1])
            latencies_xgb.append((time.perf_counter() - t_start) * 1e6)
            
    # XGBoost params: 100 trees * (2^3 leaves + 7 internal split conditions) = 1500 params
    n_params_xgb = 100 * (2**3 + (2**3 - 1))
    
    models_dict["XGBoost"] = {
        "architecture_type": "Gradient Boosted Decision Trees",
        "trainable_parameters": n_params_xgb,
        "training_time_sec": round(t_train_xgb, 3),
        "train_time_per_epoch_ms": round((t_train_xgb / 100.0) * 1000, 2),
        "inference_latency_mean_us": round(float(np.mean(latencies_xgb)), 2),
        "inference_latency_std_us": round(float(np.std(latencies_xgb)), 2),
        "asymptotic_time_complexity": "O(T * d_max * N * D * log(N))",
        "asymptotic_inference_complexity": "O(T * d_max)"
    }
    
    # 4. Classical MLP (30 -> 16 -> 8 -> 1)
    clf_mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=200, random_state=42)
    t0 = time.perf_counter()
    clf_mlp.fit(X_train, y_train)
    t_train_mlp = time.perf_counter() - t0
    
    latencies_mlp = []
    for _ in range(10):
        for i in range(min(100, n_test)):
            t_start = time.perf_counter()
            _ = clf_mlp.predict_proba(X_test[i:i+1])
            latencies_mlp.append((time.perf_counter() - t_start) * 1e6)
            
    n_params_mlp = (30 * 16 + 16) + (16 * 8 + 8) + (8 * 1 + 1)
    
    models_dict["Classical MLP"] = {
        "architecture_type": "Multi-Layer Perceptron",
        "trainable_parameters": n_params_mlp,
        "training_time_sec": round(t_train_mlp, 3),
        "train_time_per_epoch_ms": round((t_train_mlp / clf_mlp.n_iter_) * 1000, 2),
        "inference_latency_mean_us": round(float(np.mean(latencies_mlp)), 2),
        "inference_latency_std_us": round(float(np.std(latencies_mlp)), 2),
        "asymptotic_time_complexity": "O(E * N * sum(h_i * h_{i+1}))",
        "asymptotic_inference_complexity": "O(sum(h_i * h_{i+1}))"
    }
    
    # 5. Ridge Classifier
    clf_ridge = RidgeClassifier(random_state=42)
    t0 = time.perf_counter()
    clf_ridge.fit(X_train, y_train)
    t_train_ridge = time.perf_counter() - t0
    
    latencies_ridge = []
    for _ in range(10):
        for i in range(min(100, n_test)):
            t_start = time.perf_counter()
            _ = clf_ridge.decision_function(X_test[i:i+1])
            latencies_ridge.append((time.perf_counter() - t_start) * 1e6)
            
    n_params_ridge = 30 + 1
    models_dict["Ridge Classifier"] = {
        "architecture_type": "Linear Regularized Classifier",
        "trainable_parameters": n_params_ridge,
        "training_time_sec": round(t_train_ridge, 4),
        "train_time_per_epoch_ms": round(t_train_ridge * 1000, 2),
        "inference_latency_mean_us": round(float(np.mean(latencies_ridge)), 2),
        "inference_latency_std_us": round(float(np.std(latencies_ridge)), 2),
        "asymptotic_time_complexity": "O(N * D^2 + D^3)",
        "asymptotic_inference_complexity": "O(D)"
    }
    
    df_metrics = pd.DataFrame.from_dict(models_dict, orient="index")
    print("\n--- Summary Table: Computational Complexity and Hardware Footprint ---")
    print(df_metrics[["architecture_type", "trainable_parameters", "training_time_sec", "inference_latency_mean_us", "asymptotic_inference_complexity"]])
    
    df_metrics.to_csv(os.path.join(RESULTS_DIR, "computational_complexity_summary.csv"))
    with open(os.path.join(RESULTS_DIR, "computational_complexity_summary.json"), "w") as f:
        json.dump(models_dict, f, indent=2)
        
    return models_dict

if __name__ == "__main__":
    benchmark_models()
