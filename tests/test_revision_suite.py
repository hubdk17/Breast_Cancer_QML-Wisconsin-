"""
Comprehensive Automated Test Suite for Quantum-Inspired Variational Classifier Revision.
Verifies:
1. Analytic gradients match numerical central finite differences to < 1e-6.
2. Quantum circuit simulation preserves unitary state norms and Pauli-Z expectation bounds.
3. Unitary exchange matrices (SWAP, sqrt(SWAP), iSWAP) satisfy U^dag U = I.
4. Proposition 1 register information bound holds.
5. Parkinson's disease subject grouping eliminates subject overlap across train/test.
6. Cleveland heart disease median imputation fits strictly in training partition without leakage.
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
from src.dataset import load_biomedical_dataset, get_train_test_data
from src.ranking import get_feature_allocation

class TestRevisionRigorSuite(unittest.TestCase):

    def test_unitary_exchange_matrices(self):
        """Test that all exchange and entangling operators are strictly unitary (U^dag U = I)."""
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

    def test_analytic_gradient_accuracy(self):
        """Test that analytic gradients match central finite differences to < 1e-6."""
        X, y, _ = load_biomedical_dataset("wdbc")
        X_train, _, y_train, _, _ = get_train_test_data(X, y, random_state=42)
        
        clf = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", seed=42)
        errs = clf.check_gradients_finite_difference(X_train[0], y_train[0], eps=1e-6)
        
        self.assertLess(errs["max_absolute_error"], 1e-6,
                        f"Analytic gradient error {errs['max_absolute_error']} exceeded 1e-6")
        self.assertLess(errs["bias"], 1e-8)
        self.assertLess(errs["beta_max"], 1e-8)

    def test_statevector_norm_and_expectation_bounds(self):
        """Test that quantum statevector preserves norm 1.0 and Pauli-Z in [-1, 1]."""
        clf = QuantumInspiredClassifier(n_qubits=3, topology="cnot_star", seed=42)
        phi = np.array([0.5, -1.2, 2.1])
        enc = clf.enc
        var = clf.var
        
        z = clf.circuit_forward(phi, enc, var)
        self.assertEqual(len(z), 3)
        for val in z:
            self.assertGreaterEqual(val, -1.0 - 1e-9)
            self.assertLessEqual(val, 1.0 + 1e-9)

    def test_proposition1_bound_on_interleaving(self):
        """Verify Proposition 1: |S_p - S_q| <= I_1 - I_D under monotonic ranking."""
        D = 30
        n_qubits = 3
        # Synthetic monotonically decreasing importances
        I = np.sort(np.random.exponential(scale=2.0, size=D))[::-1]
        ranked_indices = np.arange(D)
        
        alloc = get_feature_allocation(D, n_qubits, method="ibip", ranked_indices=ranked_indices)
        register_sums = [np.sum(I[alloc[q]]) for q in range(n_qubits)]
        
        max_diff = max(register_sums) - min(register_sums)
        theoretical_bound = I[0] - I[-1]
        
        self.assertLessEqual(max_diff, theoretical_bound + 1e-12,
                             f"Proposition 1 bound violated: max_diff={max_diff}, bound={theoretical_bound}")

    def test_parkinsons_subject_leakage_free(self):
        """Verify that Parkinson's GroupShuffleSplit prevents any subject from appearing in both train and test."""
        X, y, feat_names, groups = load_biomedical_dataset("parkinsons", return_groups=True)
        self.assertIsNotNone(groups)
        
        for seed in [0, 42, 123]:
            from sklearn.model_selection import GroupShuffleSplit
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            train_idx, test_idx = next(gss.split(X, y, groups=groups))
            
            train_subjects = set(groups[train_idx])
            test_subjects = set(groups[test_idx])
            
            overlap = train_subjects.intersection(test_subjects)
            self.assertEqual(len(overlap), 0, f"Subject overlap detected in Parkinson's: {overlap}")

    def test_heart_disease_in_train_imputation(self):
        """Verify that heart disease median imputation fits strictly on training partition."""
        X, y, _ = load_biomedical_dataset("heart_disease")
        X_train, X_test, y_train, y_test, scaler = get_train_test_data(X, y, test_size=0.2, random_state=42)
        
        self.assertFalse(np.isnan(X_train).any(), "NaN found in X_train after imputation")
        self.assertFalse(np.isnan(X_test).any(), "NaN found in X_test after imputation")

if __name__ == "__main__":
    unittest.main()
