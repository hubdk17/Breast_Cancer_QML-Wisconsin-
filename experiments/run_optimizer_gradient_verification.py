"""
Experiments for Reviewer Comment 8:
1. Validate BOTH exact expectation-level PSR ('exact') and R1 sigmoid-level shift ('approx')
   gradients against central finite differences (eps = 1e-6).
2. Matched optimizer comparison across standard 5 seeds [0, 42, 123, 777, 2025]
   with positive_label = 0 (Malignant positive) on WDBC 3-qubit CNOT-Star (Sequential & IBIP):
   - SuperGD (exact PSR, lr=0.01, lam=0.5)
   - SuperGD (R1 approx PSR, lr=0.01, lam=0.5)
   - Adam (exact PSR, lr=0.005)
   - SGD (exact PSR, lr=0.01)
3. Optimization initialization variability on fixed split (seed 42, 10 parameter initializations).
4. 2D hyperparameter sensitivity sweep across eta and lambda.
5. Clean publication Figure 6 (loss & test accuracy convergence curves).
"""

import os
import sys
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import compute_feature_ranking, get_feature_allocation
from src.models import QuantumInspiredClassifier
from src.evaluation import compute_classification_metrics

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "optimizer_ablation")
os.makedirs(RESULTS_DIR, exist_ok=True)
FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "figures", "revision")
os.makedirs(FIGURES_DIR, exist_ok=True)

SEEDS_5 = [0, 42, 123, 777, 2025]


def run_gradient_verification():
    print("=" * 75, flush=True)
    print("STEP 1: Gradient Verification vs Central Finite Differences (eps = 1e-6)", flush=True)
    print("=" * 75, flush=True)

    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, _, y_train, _, _ = get_train_test_data(X, y, random_state=42)
    clf = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", grad_mode="exact", seed=42)

    out = {"epsilon": 1e-6}
    for mode in ["exact", "approx"]:
        per_sample = []
        max_errs, mean_errs, cos_sims = [], [], []
        for i in range(5):
            errs = clf.check_gradients_finite_difference(X_train[i], y_train[i], eps=1e-6, grad_mode=mode)
            per_sample.append(errs)
            max_errs.append(errs["max_absolute_error"])
            mean_errs.append(errs["mean_absolute_error"])
            cos_sims.append(errs["cosine_similarity"])
        out[mode] = {
            "per_sample": per_sample,
            "overall_max_error": float(max(max_errs)),
            "mean_max_error": float(np.mean(max_errs)),
            "mean_abs_error": float(np.mean(mean_errs)),
            "mean_cosine_similarity": float(np.mean(cos_sims)),
            "min_cosine_similarity": float(np.min(cos_sims)),
            "verified_under_1e6": bool(max(max_errs) < 1e-6)
        }
        print(
            f"  Mode={mode.upper():6s} | Overall Max Err: {max(max_errs):.3e} | "
            f"Mean Abs Err: {np.mean(mean_errs):.3e} | Mean Cos Sim: {np.mean(cos_sims):.6f} | "
            f"<1e-6: {max(max_errs) < 1e-6}",
            flush=True
        )

    out["overall_max_error"] = out["exact"]["overall_max_error"]
    out["verified_under_1e5"] = bool(out["exact"]["overall_max_error"] < 1e-5)

    with open(os.path.join(RESULTS_DIR, "gradient_verification.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def _opt_worker(args):
    label, opt, grad_mode, lr, lam, alloc_method, split_seed, init_seed, epochs = args
    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=split_seed)
    if alloc_method == "ibip":
        ranked, _ = compute_feature_ranking(X_train, y_train, method="xgboost", random_state=split_seed, n_repeats=15)
        q_idx = get_feature_allocation(30, 3, "ibip", ranked_indices=ranked)
    else:
        q_idx = get_feature_allocation(30, 3, "sequential")

    clf = QuantumInspiredClassifier(
        n_qubits=3,
        topology="cnot_star",
        feature_indices=q_idx,
        lr=lr,
        lam=lam,
        optimizer=opt,
        grad_mode=grad_mode,
        seed=init_seed
    )
    history = clf.fit(X_train, y_train, epochs=epochs, X_val=X_test, y_val=y_test, verbose=False)
    p_test = clf.predict_proba(X_test)
    pred_test = clf.predict(X_test)
    m = compute_classification_metrics(y_test, pred_test, p_test, positive_label=0)

    return {
        "label": label,
        "alloc": alloc_method,
        "split_seed": split_seed,
        "init_seed": init_seed,
        "train_loss": history["train_loss"],
        "val_acc": history["val_acc"],
        "accuracy": m["accuracy"],
        "sensitivity": m["sensitivity"],
        "specificity": m["specificity"],
        "f1": m["f1"],
        "roc_auc": m["roc_auc"]
    }


def run_optimizer_comparison(epochs=50, max_workers=8):
    print("\n" + "=" * 75, flush=True)
    print("STEP 2: Matched Optimizer Comparison (5 Standard Seeds, Malignant=Pos)", flush=True)
    print("=" * 75, flush=True)

    configs = [
        ("supergd_exact", "supergd", "exact", 0.01, 0.5),
        ("supergd_approx", "supergd", "approx", 0.01, 0.5),
        ("adam", "adam", "exact", 0.005, 0.0),
        ("sgd", "sgd", "exact", 0.01, 0.0),
    ]
    tasks = []
    for alloc in ["sequential", "ibip"]:
        for label, opt, gm, lr, lam in configs:
            for seed in SEEDS_5:
                tasks.append((label, opt, gm, lr, lam, alloc, seed, seed, epochs))

    grouped = {(alloc, cfg[0]): [] for alloc in ["sequential", "ibip"] for cfg in configs}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_opt_worker, t) for t in tasks]
        for f in as_completed(futures):
            r = f.result()
            grouped[(r["alloc"], r["label"])].append(r)

    summary = {"sequential": {}, "ibip": {}}
    for alloc in ["sequential", "ibip"]:
        print(f"\n--- Allocation: {alloc.upper()} ---", flush=True)
        for label, _, _, _, _ in configs:
            runs = sorted(grouped[(alloc, label)], key=lambda d: d["split_seed"])
            accs = [d["accuracy"] for d in runs]
            sens = [d["sensitivity"] for d in runs]
            specs = [d["specificity"] for d in runs]
            f1s = [d["f1"] for d in runs]
            aucs = [d["roc_auc"] for d in runs]
            loss_mat = np.array([d["train_loss"] for d in runs])
            acc_mat = np.array([d["val_acc"] for d in runs])

            summary[alloc][label] = {
                "test_accuracy_mean": float(np.mean(accs)),
                "test_accuracy_std": float(np.std(accs, ddof=1)),
                "test_sensitivity_mean": float(np.mean(sens)),
                "test_sensitivity_std": float(np.std(sens, ddof=1)),
                "test_specificity_mean": float(np.mean(specs)),
                "test_specificity_std": float(np.std(specs, ddof=1)),
                "test_f1_mean": float(np.mean(f1s)),
                "test_f1_std": float(np.std(f1s, ddof=1)),
                "test_roc_auc_mean": float(np.mean(aucs)),
                "test_roc_auc_std": float(np.std(aucs, ddof=1)),
                "mean_trajectory": {
                    "train_loss": np.mean(loss_mat, axis=0).tolist(),
                    "train_loss_std": np.std(loss_mat, axis=0, ddof=1).tolist(),
                    "val_acc": np.mean(acc_mat, axis=0).tolist(),
                    "val_acc_std": np.std(acc_mat, axis=0, ddof=1).tolist()
                }
            }
            print(
                f"  {label:15s}: Acc={np.mean(accs):.2f}+/-{np.std(accs, ddof=1):.2f}% | "
                f"Sens={np.mean(sens):.2f}% | Spec={np.mean(specs):.2f}% | "
                f"AUC={np.mean(aucs):.4f}+/-{np.std(aucs, ddof=1):.4f}",
                flush=True
            )

    with open(os.path.join(RESULTS_DIR, "optimizer_comparison.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Generate Figure 6 (convergence trajectories on primary Sequential CNOT-Star configuration)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=300)
    epochs_range = np.arange(1, epochs + 1)
    styles = {
        "supergd_exact": ("#2a5caa", "-", "SuperGD (exact PSR)"),
        "supergd_approx": ("#e0a040", "--", "SuperGD (R1 shift est.)"),
        "adam": ("#2e8b57", "-.", "Adam (exact PSR)"),
        "sgd": ("#7f8fa6", ":", "SGD (exact PSR)")
    }
    for label, (col, ls, nice) in styles.items():
        tr = summary["sequential"][label]["mean_trajectory"]
        mu_l, sd_l = np.array(tr["train_loss"]), np.array(tr["train_loss_std"])
        mu_a, sd_a = np.array(tr["val_acc"]), np.array(tr["val_acc_std"])
        ax1.plot(epochs_range, mu_l, color=col, ls=ls, lw=1.6, label=nice)
        ax1.fill_between(epochs_range, mu_l - sd_l, mu_l + sd_l, color=col, alpha=0.10)
        ax2.plot(epochs_range, mu_a, color=col, ls=ls, lw=1.6, label=nice)
        ax2.fill_between(epochs_range, np.clip(mu_a - sd_a, 0, 100), np.clip(mu_a + sd_a, 0, 100), color=col, alpha=0.10)

    ax1.set_xlabel("Epoch", fontsize=9.5)
    ax1.set_ylabel("Training BCE loss", fontsize=9.5)
    ax1.set_title("(a) Training loss trajectory", fontsize=10)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    ax2.set_xlabel("Epoch", fontsize=9.5)
    ax2.set_ylabel("Test accuracy (%)", fontsize=9.5)
    ax2.set_title("(b) Held-out test accuracy", fontsize=10)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.set_ylim(82, 100.5)

    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "fig6_optimizer_convergence.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved convergence figure to {fig_path}", flush=True)
    return summary


def run_init_variability(n_inits=10, epochs=50, max_workers=8):
    print("\n" + "=" * 75, flush=True)
    print("STEP 3: Parameter Initialization Variability on Fixed Split (Seed 42)", flush=True)
    print("=" * 75, flush=True)

    configs = [
        ("supergd_exact", "supergd", "exact", 0.01, 0.5),
        ("adam", "adam", "exact", 0.005, 0.0),
        ("sgd", "sgd", "exact", 0.01, 0.0),
    ]
    tasks = [
        (label, opt, gm, lr, lam, "sequential", 42, 1000 + k, epochs)
        for label, opt, gm, lr, lam in configs
        for k in range(n_inits)
    ]
    grouped = {cfg[0]: [] for cfg in configs}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_opt_worker, t) for t in tasks]):
            r = f.result()
            grouped[r["label"]].append(r)

    out = {}
    for label, _, _, _, _ in configs:
        runs = sorted(grouped[label], key=lambda d: d["init_seed"])
        accs = [d["accuracy"] for d in runs]
        aucs = [d["roc_auc"] for d in runs]
        out[label] = {
            "n_inits": n_inits,
            "fixed_split_seed": 42,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)),
            "accuracy_min": float(np.min(accs)),
            "accuracy_max": float(np.max(accs)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs, ddof=1))
        }
        print(
            f"  {label:15s}: Init-only Acc = {np.mean(accs):.2f}+/-{np.std(accs, ddof=1):.2f}% "
            f"(range {np.min(accs):.2f}–{np.max(accs):.2f}%)",
            flush=True
        )

    with open(os.path.join(RESULTS_DIR, "init_variability.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


def _sweep_worker(args):
    eta, lam, epochs = args
    X, y, _ = load_biomedical_dataset("wdbc")
    X_train, X_test, y_train, y_test, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)
    q_seq = get_feature_allocation(30, 3, "sequential")

    clf = QuantumInspiredClassifier(
        n_qubits=3, topology="cnot_star", feature_indices=q_seq,
        lr=eta, lam=lam, optimizer="supergd", grad_mode="exact", seed=42
    )
    history = clf.fit(X_train, y_train, epochs=epochs, X_val=X_test, y_val=y_test, verbose=False)
    p_test = clf.predict_proba(X_test)
    pred_test = clf.predict(X_test)
    m = compute_classification_metrics(y_test, pred_test, p_test, positive_label=0)
    return {
        "eta": eta, "lam": lam,
        "accuracy": m["accuracy"],
        "sensitivity": m["sensitivity"],
        "specificity": m["specificity"],
        "f1": m["f1"],
        "roc_auc": m["roc_auc"],
        "final_loss": history["train_loss"][-1]
    }


def run_hyperparameter_sensitivity_sweep(max_workers=8):
    print("\n" + "=" * 75, flush=True)
    print("STEP 4: Hyperparameter Sensitivity Sweep for eta and lambda (25 Grid Points)", flush=True)
    print("=" * 75, flush=True)

    eta_values = [0.001, 0.005, 0.01, 0.05, 0.1]
    lambda_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    tasks = [(eta, lam, 50) for eta in eta_values for lam in lambda_values]

    sweep_grid = {str(eta): {} for eta in eta_values}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for f in as_completed([ex.submit(_sweep_worker, t) for t in tasks]):
            res = f.result()
            sweep_grid[str(res["eta"])][str(res["lam"])] = {
                "test_accuracy": res["accuracy"],
                "test_sensitivity": res["sensitivity"],
                "test_specificity": res["specificity"],
                "test_f1": res["f1"],
                "test_roc_auc": res["roc_auc"],
                "final_train_loss": res["final_loss"]
            }

    for eta in eta_values:
        row_str = " | ".join(f"lam={lam}:{sweep_grid[str(eta)][str(lam)]['test_accuracy']:.2f}%" for lam in lambda_values)
        print(f"  eta={eta:<5.3f}: {row_str}", flush=True)

    with open(os.path.join(RESULTS_DIR, "hyperparameter_sensitivity_sweep.json"), "w") as f:
        json.dump(sweep_grid, f, indent=2)
    return sweep_grid


if __name__ == "__main__":
    run_gradient_verification()
    run_optimizer_comparison(epochs=50, max_workers=8)
    run_init_variability(n_inits=10, epochs=50, max_workers=8)
    run_hyperparameter_sensitivity_sweep(max_workers=8)
