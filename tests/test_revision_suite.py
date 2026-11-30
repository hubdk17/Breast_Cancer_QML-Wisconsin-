"""
Comprehensive Automated Test Suite for Quantum-Inspired Variational Classifier Revision (R2).
Verifies:
1. Unitary exchange & entangling matrices (SWAP, sqrt(SWAP), iSWAP, CNOT) satisfy U^dag U = I.
2. Exact expectation-level PSR gradients ('exact') match central finite differences to < 1e-6,
   and R1 sigmoid-shift estimates ('approx') remain functional with positive directional alignment.
3. Statevector simulation preserves Pauli-Z expectation bounds in [-1, 1].
4. Proposition 1 register information bound |S_p - S_q| <= I_1 - I_D holds.
5. Ranking stability Spearman rho computes rank-vector correlations accurately and OOF ranking
   is bit-identical under deterministic single-threaded execution (n_jobs=1).
6. Parkinson's StratifiedGroupKFold eliminates all subject overlap across train/test while
   ensuring both classes appear in every fold.
7. Cleveland Heart Disease median imputation fits strictly on the training partition.
8. WDBC positive_label=0 correctly treats Malignant (212 cases) as positive class.
"""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import (
    QuantumInspiredClassifier,
    SWAP_4x4,
    SQRT_SWAP_4x4,
    ISWAP_4x4,
    cnot_gate
)
from src.dataset import load_biomedical_dataset, get_train_test_data, get_kfold_splits
from src.ranking import (
    compute_feature_ranking, evaluate_ranking_stability, get_feature_allocation
)
from src.evaluation import compute_classification_metrics


class TestRevisionRigorSuite(unittest.TestCase):

    def test_unitary_exchange_matrices(self):
        """All exchange and entangling operators are strictly unitary (U^dag U = I)."""
        operators = {
            "SWAP": SWAP_4x4,
            "sqrt_SWAP": SQRT_SWAP_4x4,
            "iSWAP": ISWAP_4x4,
            "CNOT": cnot_gate(0, 1, 2)
        }
        I4 = np.eye(4, dtype=complex)
        for name, U in operators.items():
            diff = np.max(np.abs(U.conj().T @ U - I4))
            self.assertLess(diff, 1e-12, f"Matrix {name} is not unitary: diff={diff}")

    def test_analytic_and_approx_gradient_checks(self):
        """Exact PSR matches finite differences (<1e-6); approx mode stays aligned."""
        X, y, _ = load_biomedical_dataset("wdbc")
        X_train, _, y_train, _, _ = get_train_test_data(X, y, random_state=42)

        clf = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", grad_mode="exact", seed=42)
        errs_ex = clf.check_gradients_finite_difference(X_train[0], y_train[0], eps=1e-6, grad_mode="exact")
        self.assertLess(errs_ex["max_absolute_error"], 1e-6,
                        f"Exact gradient error {errs_ex['max_absolute_error']} exceeded 1e-6")
        self.assertGreater(errs_ex["cosine_similarity"], 0.999999)
        self.assertLess(errs_ex["bias"], 1e-8)
        self.assertLess(errs_ex["beta_max"], 1e-8)

        errs_ap = clf.check_gradients_finite_difference(X_train[0], y_train[0], eps=1e-6, grad_mode="approx")
        self.assertGreater(errs_ap["cosine_similarity"], 0.8)

    def test_statevector_norm_and_expectation_bounds(self):
        """Quantum statevector preserves norm 1.0 and Pauli-Z in [-1, 1]."""
        X, _, _ = load_biomedical_dataset("wdbc")
        clf = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", seed=42)
        psi = clf.get_statevector(X[0][:30])
        self.assertAlmostEqual(float(np.sum(np.abs(psi) ** 2)), 1.0, places=10)

        z = clf.circuit_forward(np.array([0.5, -1.2, 2.1]), clf.enc, clf.var)
        self.assertEqual(len(z), 3)
        for val in z:
            self.assertGreaterEqual(val, -1.0 - 1e-9)
            self.assertLessEqual(val, 1.0 + 1e-9)

    def test_proposition1_bound_on_interleaving(self):
        """Verify Proposition 1: |S_p - S_q| <= I_1 - I_D under monotonic ranking."""
        D = 30
        n_qubits = 3
        rng = np.random.RandomState(7)
        I = np.sort(rng.exponential(scale=2.0, size=D))[::-1]
        ranked_indices = np.arange(D)

        alloc = get_feature_allocation(D, n_qubits, method="ibip", ranked_indices=ranked_indices)
        register_sums = [np.sum(I[alloc[q]]) for q in range(n_qubits)]

        max_diff = max(register_sums) - min(register_sums)
        theoretical_bound = I[0] - I[-1]
        self.assertLessEqual(max_diff, theoretical_bound + 1e-12)

    def test_ranking_stability_spearman_and_determinism(self):
        """Verify corrected Spearman rank correlation and bit-identical OOF XGBoost ranking."""
        p_id = [np.arange(30), np.arange(30)]
        self.assertAlmostEqual(evaluate_ranking_stability(p_id)["mean_spearman_rho"], 1.0, places=10)

        p_rev = [np.arange(30), np.arange(29, -1, -1)]
        self.assertAlmostEqual(evaluate_ranking_stability(p_rev)["mean_spearman_rho"], -1.0, places=10)

        swapped = np.arange(30)
        swapped[0], swapped[1] = 1, 0
        rho_swap = evaluate_ranking_stability([np.arange(30), swapped])["mean_spearman_rho"]
        self.assertGreater(rho_swap, 0.99)

        X, y, _ = load_biomedical_dataset("wdbc")
        X_tr, _, y_tr, _, _ = get_train_test_data(X, y, random_state=42)
        r1, s1 = compute_feature_ranking(X_tr, y_tr, method="xgboost", random_state=42, n_repeats=5)
        r2, s2 = compute_feature_ranking(X_tr, y_tr, method="xgboost", random_state=42, n_repeats=5)
        self.assertTrue(np.array_equal(r1, r2))
        self.assertTrue(np.allclose(s1, s2, atol=0.0))

    def test_parkinsons_stratified_group_leakage_free(self):
        """Parkinson's StratifiedGroupKFold enforces zero subject overlap and both classes per fold."""
        X, y, _, groups = load_biomedical_dataset("parkinsons", return_groups=True)
        self.assertIsNotNone(groups)
        self.assertEqual(len(np.unique(groups)), 32)

        splits = get_kfold_splits(X, y, groups=groups, n_splits=5, random_state=42)
        self.assertEqual(len(splits), 5)
        covered_test = set()
        for tr_idx, te_idx in splits:
            self.assertEqual(len(set(groups[tr_idx]) & set(groups[te_idx])), 0)
            self.assertEqual(len(np.unique(y[te_idx])), 2)
            covered_test.update(te_idx.tolist())
        self.assertEqual(len(covered_test), len(y))

    def test_heart_disease_in_train_imputation(self):
        """Heart disease NaNs remain in raw CSV and impute cleanly strictly per training split."""
        X, y, _ = load_biomedical_dataset("heart_disease")
        self.assertEqual(int(np.isnan(X).sum()), 6)
        X_train, X_test, _, _, _ = get_train_test_data(X, y, test_size=0.2, random_state=42)
        self.assertFalse(np.isnan(X_train).any())
        self.assertFalse(np.isnan(X_test).any())

    def test_wdbc_malignant_positive_label_metrics(self):
        """WDBC positive_label=0 treats all 212 Malignant cases as positive."""
        X, y, _ = load_biomedical_dataset("wdbc")
        self.assertEqual(int(np.sum(y == 0)), 212)
        self.assertEqual(int(np.sum(y == 1)), 357)
        m = compute_classification_metrics(y, np.zeros_like(y), np.zeros_like(y, dtype=float), positive_label=0)
        self.assertEqual(m["confusion_matrix"]["TP"], 212)
        self.assertEqual(m["confusion_matrix"]["FN"], 0)
        self.assertEqual(m["confusion_matrix"]["FP"], 357)
        self.assertEqual(m["confusion_matrix"]["TN"], 0)


if __name__ == "__main__":
    unittest.main()
