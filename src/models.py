"""
Quantum-Inspired Variational Classifier (QIVC).
High-speed statevector simulation in Hilbert space H = (C^2)^N (N=2 or N=3) using tensor contractions:
- Trainable classical feature projection layers: phi_q = pi * tanh(W_q^T x_q / sqrt(|x_q|))
- Parameterized quantum rotation encoding: Ry(phi_q) and Rz(e_q)
- Interaction topology layer (CNOT-Star, CNOT-Chain, CNOT-Ring, SWAP, sqrtSWAP, iSWAP, etc.)
- Trainable variational rotation layer: Ry(v_q), Rz(v_q)
- Pauli-Z expectation measurements: <Z_q>
- Readout layer: logit = sum_q (beta_q * <Z_q>) + bias, prob = sigmoid(logit)
- Optimization via Superpositional Gradient Descent (SuperGD), Parameter Shift Rule (PSR),
  and Finite Difference / Analytical projection gradients.
"""

import numpy as np
from src.quantum_circuit import (
    Ry, Rz, cnot_gate, two_qubit_gate_full,
    SWAP_4x4, SQRT_SWAP_4x4, ISWAP_4x4, get_z_operator, expectation_value
)
from src.optimizers import supergd_update, standard_sgd_update, AdamOptimizer

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

def bce_loss(y_true, y_prob, eps=1e-7):
    p = np.clip(y_prob, eps, 1.0 - eps)
    return - (y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))

class QuantumInspiredClassifier:
    def __init__(self, n_qubits=3, topology="cnot_star", feature_indices=None,
                 lr=0.01, lam=0.5, optimizer="supergd", grad_mode="exact", eps_fd=1e-4, seed=42,
                 legacy_r1=False):
        """
        legacy_r1=True reproduces the R1 training rule exactly: SuperGD with the
        sigmoid-level shift estimator, applied in place parameter group by parameter
        group (readout -> encoding -> variational -> projection) within each sample.
        It is used only to regenerate the R1 tables (Tables 3-9). All R2 analyses use
        the default: exact expectation-level parameter-shift gradients, all groups
        computed first and then updated together.
        """
        self.legacy_r1 = bool(legacy_r1)
        self.n_qubits = n_qubits
        self.topology = topology.lower()
        self.feature_indices = feature_indices
        self.lr = lr
        self.lam = lam
        self.optimizer = optimizer.lower()
        self.grad_mode = grad_mode.lower()
        self.eps_fd = eps_fd
        self.seed = seed
        
        # Build basis state |0...0>
        self.dim = 2 ** n_qubits
        self.psi0 = np.zeros(self.dim, dtype=complex)
        self.psi0[0] = 1.0
        
        # Precompute Z operators
        self.Z_ops = [get_z_operator(q, n_qubits) for q in range(n_qubits)]
        
        # Build topology interaction operators
        self.interaction_matrices = self._build_interaction_operators()
        
        # Initialize parameters
        self.reset_parameters(seed=seed)
        
    def _build_interaction_operators(self):
        ops = []
        n = self.n_qubits
        top = self.topology
        
        if n == 2:
            if top == "swap":
                ops.append(SWAP_4x4)
            elif top in ["sqrtswap", "sqrt_swap"]:
                ops.append(SQRT_SWAP_4x4)
            elif top == "iswap":
                ops.append(ISWAP_4x4)
            elif top in ["cnot", "cnot01"]:
                ops.append(cnot_gate(0, 1, 2))
            elif top == "cnot10":
                ops.append(cnot_gate(1, 0, 2))
            elif top in ["none", "independent"]:
                pass
            else:
                raise ValueError(f"Unknown 2-qubit topology: {top}")
        elif n == 3:
            if top == "cnot_star":
                ops.append(cnot_gate(0, 1, 3))
                ops.append(cnot_gate(0, 2, 3))
            elif top == "cnot_chain":
                ops.append(cnot_gate(0, 1, 3))
                ops.append(cnot_gate(1, 2, 3))
            elif top == "cnot_ring":
                ops.append(cnot_gate(0, 1, 3))
                ops.append(cnot_gate(1, 2, 3))
                ops.append(cnot_gate(2, 0, 3))
            elif top == "swap_chain":
                ops.append(two_qubit_gate_full(SWAP_4x4, 0, 1, 3))
                ops.append(two_qubit_gate_full(SWAP_4x4, 1, 2, 3))
            elif top == "swap_star":
                ops.append(two_qubit_gate_full(SWAP_4x4, 0, 1, 3))
                ops.append(two_qubit_gate_full(SWAP_4x4, 0, 2, 3))
            elif top in ["full_mesh", "all_to_all"]:
                ops.append(cnot_gate(0, 1, 3))
                ops.append(cnot_gate(1, 2, 3))
                ops.append(cnot_gate(0, 2, 3))
            elif top in ["none", "independent"]:
                pass
            else:
                raise ValueError(f"Unknown 3-qubit topology: {top}")
        else:
            raise ValueError(f"Unsupported qubit count: {n}")
            
        return ops

    def reset_parameters(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
            
        n = self.n_qubits
        if self.feature_indices is None:
            k = 30 // n
            self.feature_indices = [np.arange(q * k, (q + 1) * k) for q in range(n)]
            
        # Projection weights W_q
        self.W = []
        for q in range(n):
            n_feat = len(self.feature_indices[q])
            w = np.random.randn(n_feat) / np.sqrt(max(n_feat, 1))
            self.W.append(w)
            
        # Encoding angles e_q and variational angles v_q
        self.enc = np.random.randn(n) * 0.1
        self.var = np.random.randn(n) * 0.1
        
        # Readout weights and bias
        self.beta = np.random.randn(n) * 0.1
        self.bias = 0.0
        
        if self.optimizer == "adam":
            self.adam = AdamOptimizer(lr=self.lr)

    def compute_phi(self, x, W_override=None):
        W_list = self.W if W_override is None else W_override
        phi = np.zeros(self.n_qubits)
        for q in range(self.n_qubits):
            idx = self.feature_indices[q]
            u = np.dot(W_list[q], x[idx]) / np.sqrt(len(idx))
            phi[q] = np.pi * np.tanh(u)
        return phi

    def circuit_forward(self, phi, enc_angles, var_angles):
        """
        High-speed tensor-contraction statevector evolution.
        Supports unified or split (var_z, var_y) variational parameters.
        """
        n = self.n_qubits
        if isinstance(var_angles, (tuple, list)) and len(var_angles) == 2:
            var_z, var_y = var_angles
        else:
            var_z, var_y = var_angles, var_angles
        
        if n == 2:
            s = np.zeros((2, 2), dtype=complex)
            s[0, 0] = 1.0
            
            # Encoding: Rz(enc) @ Ry(phi)
            U0 = Rz(enc_angles[0]) @ Ry(phi[0])
            U1 = Rz(enc_angles[1]) @ Ry(phi[1])
            s = (U0 @ s) @ U1.T
            
            # Interaction layer
            vec = s.ravel()
            for U in self.interaction_matrices:
                vec = U @ vec
            s = vec.reshape(2, 2)
            
            # Variational: Rz(var_z) @ Ry(var_y)
            V0 = Rz(var_z[0]) @ Ry(var_y[0])
            V1 = Rz(var_z[1]) @ Ry(var_y[1])
            s = (V0 @ s) @ V1.T
            
            # Expectations of Z0 and Z1
            p0 = np.sum(np.abs(s[0, :]) ** 2)
            p1 = np.sum(np.abs(s[1, :]) ** 2)
            z0 = p0 - p1
            
            q0 = np.sum(np.abs(s[:, 0]) ** 2)
            q1 = np.sum(np.abs(s[:, 1]) ** 2)
            z1 = q0 - q1
            return np.array([z0, z1])
            
        elif n == 3:
            s = np.zeros((2, 2, 2), dtype=complex)
            s[0, 0, 0] = 1.0
            
            # Encoding: Rz(enc) @ Ry(phi)
            U0 = Rz(enc_angles[0]) @ Ry(phi[0])
            U1 = Rz(enc_angles[1]) @ Ry(phi[1])
            U2 = Rz(enc_angles[2]) @ Ry(phi[2])
            
            s = (U0 @ s.reshape(2, 4)).reshape(2, 2, 2)
            s = (U1 @ s.transpose(1, 0, 2).reshape(2, 4)).reshape(2, 2, 2).transpose(1, 0, 2)
            s = (s.reshape(4, 2) @ U2.T).reshape(2, 2, 2)
            
            # Interaction layer
            vec = s.ravel()
            for U in self.interaction_matrices:
                vec = U @ vec
            s = vec.reshape(2, 2, 2)
            
            # Variational: Rz(var_z) @ Ry(var_y)
            V0 = Rz(var_z[0]) @ Ry(var_y[0])
            V1 = Rz(var_z[1]) @ Ry(var_y[1])
            V2 = Rz(var_z[2]) @ Ry(var_y[2])
            
            s = (V0 @ s.reshape(2, 4)).reshape(2, 2, 2)
            s = (V1 @ s.transpose(1, 0, 2).reshape(2, 4)).reshape(2, 2, 2).transpose(1, 0, 2)
            s = (s.reshape(4, 2) @ V2.T).reshape(2, 2, 2)
            
            # Expectations of Z0, Z1, Z2
            p0 = np.sum(np.abs(s[0, :, :]) ** 2)
            p1 = np.sum(np.abs(s[1, :, :]) ** 2)
            z0 = p0 - p1
            
            q0 = np.sum(np.abs(s[:, 0, :]) ** 2)
            q1 = np.sum(np.abs(s[:, 1, :]) ** 2)
            z1 = q0 - q1
            
            r0 = np.sum(np.abs(s[:, :, 0]) ** 2)
            r1 = np.sum(np.abs(s[:, :, 1]) ** 2)
            z2 = r0 - r1
            return np.array([z0, z1, z2])
            
        else:
            raise ValueError(f"Unsupported qubit count: {n}")

    def forward(self, x, W_override=None, enc_override=None, var_override=None,
                beta_override=None, bias_override=None):
        enc = self.enc if enc_override is None else enc_override
        var = self.var if var_override is None else var_override
        beta = self.beta if beta_override is None else beta_override
        bias = self.bias if bias_override is None else bias_override
        
        phi = self.compute_phi(x, W_override=W_override)
        z = self.circuit_forward(phi, enc, var)
        
        logit = np.dot(beta, z) + bias
        prob = sigmoid(logit)
        return prob, z

    def get_statevector(self, x):
        """
        Returns full pure statevector |psi> of dimension 2^n after encoding, interaction, and variational layers.
        """
        phi = self.compute_phi(x)
        s = np.zeros(2 ** self.n_qubits, dtype=complex)
        s[0] = 1.0 # |0...0>
        
        if self.n_qubits == 2:
            U0 = Rz(self.enc[0]) @ Ry(phi[0])
            U1 = Rz(self.enc[1]) @ Ry(phi[1])
            s = (U0 @ s.reshape(2, 2)).reshape(2, 2)
            s = (s @ U1.T).reshape(2, 2)
            vec = s.ravel()
            for U in self.interaction_matrices:
                vec = U @ vec
            s = vec.reshape(2, 2)
            V0 = Rz(self.var[0]) @ Ry(self.var[0])
            V1 = Rz(self.var[1]) @ Ry(self.var[1])
            s = (V0 @ s).reshape(2, 2)
            s = (s @ V1.T).reshape(2, 2)
            return s.ravel()
        elif self.n_qubits == 3:
            U0 = Rz(self.enc[0]) @ Ry(phi[0])
            U1 = Rz(self.enc[1]) @ Ry(phi[1])
            U2 = Rz(self.enc[2]) @ Ry(phi[2])
            s = (U0 @ s.reshape(2, 4)).reshape(2, 2, 2)
            s = (U1 @ s.transpose(1, 0, 2).reshape(2, 4)).reshape(2, 2, 2).transpose(1, 0, 2)
            s = (s.reshape(4, 2) @ U2.T).reshape(2, 2, 2)
            vec = s.ravel()
            for U in self.interaction_matrices:
                vec = U @ vec
            s = vec.reshape(2, 2, 2)
            V0 = Rz(self.var[0]) @ Ry(self.var[0])
            V1 = Rz(self.var[1]) @ Ry(self.var[1])
            V2 = Rz(self.var[2]) @ Ry(self.var[2])
            s = (V0 @ s.reshape(2, 4)).reshape(2, 2, 2)
            s = (V1 @ s.transpose(1, 0, 2).reshape(2, 4)).reshape(2, 2, 2).transpose(1, 0, 2)
            s = (s.reshape(4, 2) @ V2.T).reshape(2, 2, 2)
            return s.ravel()
        else:
            raise ValueError(f"Unsupported qubit count: {self.n_qubits}")

    def compute_gradients(self, x, y, grad_mode=None):
        """
        Computes single-sample parameter gradients for (x, y).
        grad_mode='exact': Expectation-level Parameter Shift Rule with exact readout and tanh chain rule.
            Note: Because Rz(var_q) commutes with Pauli-Z measurement, dz/dvz == 0 analytically,
            so only Ry(var_q) shifts contribute to grad_var.
        grad_mode='approx': R1 sigmoid-level shift rule estimate ((p+ - p-) / 2).
        Returns dictionary of parameter gradients, predicted probability p, and sample loss.
        """
        mode = (grad_mode or self.grad_mode).lower()
        phi = self.compute_phi(x)
        z = self.circuit_forward(phi, self.enc, self.var)
        logit = np.dot(self.beta, z) + self.bias
        p = sigmoid(logit)
        dL = p - y

        grad_beta = dL * z
        grad_bias = dL

        n = self.n_qubits
        grad_enc = np.zeros(n)
        for q in range(n):
            plus, minus = self.enc.copy(), self.enc.copy()
            plus[q] += np.pi / 2.0
            minus[q] -= np.pi / 2.0
            zp = self.circuit_forward(phi, plus, self.var)
            zm = self.circuit_forward(phi, minus, self.var)
            if mode == "approx":
                pp = sigmoid(np.dot(self.beta, zp) + self.bias)
                pm = sigmoid(np.dot(self.beta, zm) + self.bias)
                grad_enc[q] = dL * (pp - pm) / 2.0
            else:
                dz_de = (zp - zm) / 2.0
                grad_enc[q] = dL * np.dot(self.beta, dz_de)

        grad_var = np.zeros(n)
        for q in range(n):
            vy_p, vy_m = self.var.copy(), self.var.copy()
            vy_p[q] += np.pi / 2.0
            vy_m[q] -= np.pi / 2.0
            zp_y = self.circuit_forward(phi, self.enc, (self.var, vy_p))
            zm_y = self.circuit_forward(phi, self.enc, (self.var, vy_m))
            if mode == "approx":
                pp = sigmoid(np.dot(self.beta, zp_y) + self.bias)
                pm = sigmoid(np.dot(self.beta, zm_y) + self.bias)
                grad_var[q] = dL * (pp - pm) / 2.0
            else:
                dz_dvy = (zp_y - zm_y) / 2.0
                grad_var[q] = dL * np.dot(self.beta, dz_dvy)

        grad_W = []
        for q in range(n):
            idx = self.feature_indices[q]
            u = np.dot(self.W[q], x[idx]) / np.sqrt(len(idx))
            dphi_du = np.pi * (1.0 - np.tanh(u) ** 2)
            du_dW = x[idx] / np.sqrt(len(idx))

            phi_p, phi_m = phi.copy(), phi.copy()
            phi_p[q] += np.pi / 2.0
            phi_m[q] -= np.pi / 2.0
            zp = self.circuit_forward(phi_p, self.enc, self.var)
            zm = self.circuit_forward(phi_m, self.enc, self.var)
            if mode == "approx":
                pp = sigmoid(np.dot(self.beta, zp) + self.bias)
                pm = sigmoid(np.dot(self.beta, zm) + self.bias)
                dlogit_or_p_dphi = (pp - pm) / 2.0
            else:
                dz_dphi = (zp - zm) / 2.0
                dlogit_or_p_dphi = np.dot(self.beta, dz_dphi)

            grad_Wq = dL * dlogit_or_p_dphi * dphi_du * du_dW
            grad_W.append(grad_Wq)

        return {
            "beta": grad_beta,
            "bias": grad_bias,
            "enc": grad_enc,
            "var": grad_var,
            "W": grad_W,
            "p": p,
            "loss": bce_loss(y, p)
        }

    def check_gradients_finite_difference(self, x, y, eps=1e-6, grad_mode=None):
        """
        Validates analytic or estimated gradients against central finite differences (eps=1e-6).
        Returns dict with per-group max error, overall max/mean abs error, and cosine similarity.
        """
        analytic_grads = self.compute_gradients(x, y, grad_mode=grad_mode)
        errors = {}
        est_vec = []
        fd_vec = []

        # 1. Check bias
        loss_p, _ = self.forward(x, bias_override=self.bias + eps)
        loss_m, _ = self.forward(x, bias_override=self.bias - eps)
        fd_bias = (bce_loss(y, loss_p) - bce_loss(y, loss_m)) / (2.0 * eps)
        errors["bias"] = float(abs(analytic_grads["bias"] - fd_bias))
        est_vec.append(float(analytic_grads["bias"]))
        fd_vec.append(float(fd_bias))

        # 2. Check beta
        err_beta = []
        for i in range(self.n_qubits):
            b_p = self.beta.copy(); b_p[i] += eps
            b_m = self.beta.copy(); b_m[i] -= eps
            lp, _ = self.forward(x, beta_override=b_p)
            lm, _ = self.forward(x, beta_override=b_m)
            fd = (bce_loss(y, lp) - bce_loss(y, lm)) / (2.0 * eps)
            err_beta.append(abs(analytic_grads["beta"][i] - fd))
            est_vec.append(float(analytic_grads["beta"][i]))
            fd_vec.append(float(fd))
        errors["beta_max"] = float(max(err_beta))

        # 3. Check enc
        err_enc = []
        for i in range(self.n_qubits):
            e_p = self.enc.copy(); e_p[i] += eps
            e_m = self.enc.copy(); e_m[i] -= eps
            lp, _ = self.forward(x, enc_override=e_p)
            lm, _ = self.forward(x, enc_override=e_m)
            fd = (bce_loss(y, lp) - bce_loss(y, lm)) / (2.0 * eps)
            err_enc.append(abs(analytic_grads["enc"][i] - fd))
            est_vec.append(float(analytic_grads["enc"][i]))
            fd_vec.append(float(fd))
        errors["enc_max"] = float(max(err_enc))

        # 4. Check var
        err_var = []
        for i in range(self.n_qubits):
            v_p = self.var.copy(); v_p[i] += eps
            v_m = self.var.copy(); v_m[i] -= eps
            lp, _ = self.forward(x, var_override=v_p)
            lm, _ = self.forward(x, var_override=v_m)
            fd = (bce_loss(y, lp) - bce_loss(y, lm)) / (2.0 * eps)
            err_var.append(abs(analytic_grads["var"][i] - fd))
            est_vec.append(float(analytic_grads["var"][i]))
            fd_vec.append(float(fd))
        errors["var_max"] = float(max(err_var))

        # 5. Check W
        err_W = []
        for q in range(self.n_qubits):
            for k in range(len(self.W[q])):
                W_p = [w.copy() for w in self.W]; W_p[q][k] += eps
                W_m = [w.copy() for w in self.W]; W_m[q][k] -= eps
                lp, _ = self.forward(x, W_override=W_p)
                lm, _ = self.forward(x, W_override=W_m)
                fd = (bce_loss(y, lp) - bce_loss(y, lm)) / (2.0 * eps)
                err_W.append(abs(analytic_grads["W"][q][k] - fd))
                est_vec.append(float(analytic_grads["W"][q][k]))
                fd_vec.append(float(fd))
        errors["W_max"] = float(max(err_W))

        est_arr = np.asarray(est_vec, dtype=float)
        fd_arr = np.asarray(fd_vec, dtype=float)
        denom = float(np.linalg.norm(est_arr) * np.linalg.norm(fd_arr))
        cos_sim = float(np.dot(est_arr, fd_arr) / denom) if denom > 1e-18 else 1.0

        max_overall = float(max(errors["bias"], errors["beta_max"], errors["enc_max"], errors["var_max"], errors["W_max"]))
        errors["max_absolute_error"] = max_overall
        errors["mean_absolute_error"] = float(np.mean(np.abs(est_arr - fd_arr)))
        errors["cosine_similarity"] = cos_sim
        return errors

    def fit_sample(self, x, y, fast_grad=True):
        """
        Online step with PSR and backprop using chosen optimizer (SuperGD, Adam, SGD).
        """
        if self.legacy_r1:
            return self._fit_sample_legacy_r1(x, y)
        grads = self.compute_gradients(x, y)
        p = grads["p"]
        
        if self.optimizer == "adam":
            self.beta = self.adam.update("beta", self.beta, grads["beta"])
            self.bias = self.adam.update("bias", self.bias, grads["bias"])
            self.enc = self.adam.update("enc", self.enc, grads["enc"])
            self.var = self.adam.update("var", self.var, grads["var"])
            for q in range(self.n_qubits):
                self.W[q] = self.adam.update(f"W_{q}", self.W[q], grads["W"][q])
        elif self.optimizer == "sgd":
            self.beta = standard_sgd_update(self.beta, grads["beta"], self.lr)
            self.bias = standard_sgd_update(self.bias, grads["bias"], self.lr)
            self.enc = standard_sgd_update(self.enc, grads["enc"], self.lr)
            self.var = standard_sgd_update(self.var, grads["var"], self.lr)
            for q in range(self.n_qubits):
                self.W[q] = standard_sgd_update(self.W[q], grads["W"][q], self.lr)
        else: # supergd
            self.beta = supergd_update(self.beta, grads["beta"], self.lr, self.lam)
            self.bias = supergd_update(self.bias, grads["bias"], self.lr, self.lam)
            self.enc = supergd_update(self.enc, grads["enc"], self.lr, self.lam)
            self.var = supergd_update(self.var, grads["var"], self.lr, self.lam)
            for q in range(self.n_qubits):
                self.W[q] = supergd_update(self.W[q], grads["W"][q], self.lr, self.lam)
                
        return p

    def _fit_sample_legacy_r1(self, x, y):
        """R1 update rule, kept verbatim for reproducing the R1 result tables."""
        phi = self.compute_phi(x)
        z = self.circuit_forward(phi, self.enc, self.var)
        p = sigmoid(np.dot(self.beta, z) + self.bias)
        dL = p - y
        self.beta = supergd_update(self.beta, dL * z, self.lr, self.lam)
        self.bias = supergd_update(self.bias, dL, self.lr, self.lam)
        n = self.n_qubits
        for q in range(n):
            plus, minus = self.enc.copy(), self.enc.copy()
            plus[q] += np.pi / 2.0
            minus[q] -= np.pi / 2.0
            pp = sigmoid(np.dot(self.beta, self.circuit_forward(phi, plus, self.var)) + self.bias)
            pm = sigmoid(np.dot(self.beta, self.circuit_forward(phi, minus, self.var)) + self.bias)
            self.enc[q] = supergd_update(self.enc[q], dL * (pp - pm) / 2.0, self.lr, self.lam)
        for q in range(n):
            plus, minus = self.var.copy(), self.var.copy()
            plus[q] += np.pi / 2.0
            minus[q] -= np.pi / 2.0
            pp = sigmoid(np.dot(self.beta, self.circuit_forward(phi, self.enc, plus)) + self.bias)
            pm = sigmoid(np.dot(self.beta, self.circuit_forward(phi, self.enc, minus)) + self.bias)
            self.var[q] = supergd_update(self.var[q], dL * (pp - pm) / 2.0, self.lr, self.lam)
        for q in range(n):
            idx = self.feature_indices[q]
            u = np.dot(self.W[q], x[idx]) / np.sqrt(len(idx))
            dphi_du = np.pi * (1.0 - np.tanh(u) ** 2)
            du_dW = x[idx] / np.sqrt(len(idx))
            phi_p, phi_m = phi.copy(), phi.copy()
            phi_p[q] += np.pi / 2.0
            phi_m[q] -= np.pi / 2.0
            pp = sigmoid(np.dot(self.beta, self.circuit_forward(phi_p, self.enc, self.var)) + self.bias)
            pm = sigmoid(np.dot(self.beta, self.circuit_forward(phi_m, self.enc, self.var)) + self.bias)
            self.W[q] = supergd_update(self.W[q], dL * (pp - pm) / 2.0 * dphi_du * du_dW, self.lr, self.lam)
        return p

    def fit(self, X_train, y_train, epochs=50, fast_grad=True, X_val=None, y_val=None, verbose=False):
        loss_history = []
        acc_history = []
        val_loss_history = []
        val_acc_history = []
        n_samples = len(X_train)
        
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            
            for i in range(n_samples):
                x = X_train[i]
                y = y_train[i]
                p = self.fit_sample(x, y, fast_grad=fast_grad)
                
                total_loss += bce_loss(y, p)
                pred = 1 if p >= 0.5 else 0
                if pred == y:
                    correct += 1
                    
            epoch_loss = total_loss / n_samples
            epoch_acc = (correct / n_samples) * 100.0
            loss_history.append(epoch_loss)
            acc_history.append(epoch_acc)
            
            if X_val is not None and y_val is not None:
                val_probs = self.predict_proba(X_val)
                val_preds = (val_probs >= 0.5).astype(int)
                val_loss = float(np.mean([bce_loss(y_val[k], val_probs[k]) for k in range(len(y_val))]))
                val_acc = float(np.mean(val_preds == y_val) * 100.0)
                val_loss_history.append(val_loss)
                val_acc_history.append(val_acc)
                
            if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
                val_str = f" | Val Acc: {val_acc_history[-1]:.2f}%" if X_val is not None else ""
                print(f"Epoch {epoch+1:2d}/{epochs:2d} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.2f}%{val_str}")
                
        if X_val is not None:
            return {
                "train_loss": loss_history,
                "train_acc": acc_history,
                "val_loss": val_loss_history,
                "val_acc": val_acc_history
            }
        return loss_history, acc_history

    def predict_proba(self, X):
        probs = np.zeros(len(X))
        for i in range(len(X)):
            phi = self.compute_phi(X[i])
            z = self.circuit_forward(phi, self.enc, self.var)
            probs[i] = sigmoid(np.dot(self.beta, z) + self.bias)
        return probs

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)
