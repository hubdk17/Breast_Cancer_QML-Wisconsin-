# Point-by-Point Response to Reviewer Comments (Revision R2)

**Journal:** *Academia Quantum*
**Title:** Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis
**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri
**Date:** 30 November 2026

We sincerely thank the Reviewer for a careful, technically grounded review of Revision 1 (R1). Each recommendation directly improved the theoretical framing, statistical rigor, data hygiene, gradient verification, and transparency of the manuscript. In Revision 2 (R2), we prepared clean (`IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx` / `.pdf`) and subtly highlighted marked (`IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx` / `.pdf`) manuscripts while keeping all R1 drafts and existing tables (Tables 1–9) and figures (Figures 1–4) intact, updating Table 2, Table 10, and Figure 5, and adding Section 2.3.1, Sections 3.9–3.12, Tables 11–14, Figure 6, and References [27]–[30].

---

### Comment 1
> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method. According to Table 3, for over 20 seeds, the accuracy difference is statistically significant (p=0.013) in favor of sequential allocation. This creates a fundamental problem: the proposed strategy is not superior to a relatively simple alternative in the principal application. The authors acknowledge this finding, which is commendable. Nevertheless, the manuscript needs to establish more clearly what constitutes the actual methodological contribution. The authors should avoid presenting IBIP as a universally preferable strategy.*

**Response:** We agree completely. Overstating IBIP when sequential allocation performs better on the principal WDBC benchmark would undermine the paper's credibility. In R2, we made three targeted revisions:
1. **Reframed Contribution (Abstract, Section 1, Section 4.1, Section 5):** We explicitly state that the contribution is *not* claiming universal superiority for IBIP, but rather formalizing and empirically characterizing the **feature-to-register allocation problem** in shallow low-qubit variational classifiers—determining when cyclic interleaving helps (preventing trailing-register concentration), when domain-aligned grouping is preferable (such as WDBC's natural mean/standard-error/worst-value factorization), and how allocation weighs relative to topology and classical baselines.
2. **Preserved Table 3 & Clarified Non-Overlapping Statistical Tests (Section 3.1, Section 3.9, Table 11):** Table 3's 20-seed result on WDBC (97.68% ± 1.15% sequential vs. 96.62% ± 1.69% IBIP, *p* = 0.013) is retained without qualification. Under non-overlapping 5-fold out-of-fold evaluation across all *N* = 569 patients (Table 11), IBIP and sequential allocation matched in overall accuracy (97.19%, McNemar *p* = 1.0000), while on 5×2 CV differences were non-significant (Dietterich *t* = 0.00, *p* = 1.00; Alpaydın *F*(10, 5) = 1.95, *p* = 0.239).
3. **Theoretical Explanation (Section 2.3.1):** Propositions 1 and 2 establish why domain-aligned sequential grouping on WDBC requires no learned ranking yet still prevents register starvation.

---

### Comment 2
> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*

**Response:** Added **Section 2.3.1 (Theoretical Analysis of Feature Allocation)** containing two formal propositions and an explicit taxonomy of operating conditions:
- **Proposition 1 (Bounded Register Information Imbalance):** Under monotonic marginal importances *I*_{1} ≥ … ≥ *I*_{D} ≥ 0 with *D* = *nK* (extending via zero-importance dummy slots when *n* ∤ *D*), round-robin IBIP satisfies 0 ≤ *S*_{p}^{IBIP} − *S*_{q}^{IBIP} ≤ *I*_{1} − *I*_{D} for any *p* < *q*, proven via round-wise telescoping and independent of register size *K* = *D*/*n*. By contrast, contiguous importance-blocking permits *O*(*K*(*I*_{1} − *I*_{D})) imbalance between register 0 and register *n* − 1.
- **Proposition 2 (Register Starvation and Effective Capacity Reduction):** When a register *q* receives standardized noise/signal-free features (*X*_{q} ⊥ (*X*_{−q}, *Y*), 𝔼[*X*_{q}] = 0), its population cross-entropy gradient vanishes at *W*_{q} = 0, its population risk minimizer is *W*_{q}^{∗} = 0 (by Jensen's inequality on convex BCE loss), and *R*_{y}(0) = *I* reduces effective data-dependent input capacity from *n* registers to *n* − 1.
- **Conditions Governing Advantage:** IBIP is expected to help when column order clusters predictors or when features are sorted contiguously by importance (avoiding importance-blocking starvation); sequential allocation is preferable when columns naturally separate into complementary, information-rich families (like WDBC and Cleveland heart disease), avoiding finite-sample ranking variance.

---

### Comment 3
> *As feature ranking is the foundation of IBIP, the following improvements are suggested: Consider computing permutation importance using out-of-fold predictions or a validation partition within the training data. Evaluate the stability of feature rankings across different random seeds. Report the frequency with which individual features appear among the top-ranked features. Investigate the sensitivity of IBIP to alternative importance measures. Ensure deterministic execution of the feature-ranking procedure. The sensitivity analysis in Section 3.5 is useful, but it does not fully resolve the issue of ranking stability.*

**Response:** Every point has been implemented in `src/ranking.py` and `experiments/run_ranking_rigor_stability.py`, and added to **Section 2.2, Section 3.5, Section 3.10, and Table 12**:
1. **Out-of-Fold Permutation Importance (`use_oof=True`):** Computes 5-fold stratified internal cross-validation inside each training partition so permutation loss is measured on validation folds unseen by the tree ensemble.
2. **Seed & Split Stability (Rank-Vector Spearman ρ and Jaccard Overlap):** Evaluated across both 10 RNG seeds on a fixed training split and 10 distinct 80:20 splits (Table 12). Mutual information (split ρ = 0.9820, Top-10 Jaccard = 1.0000), ANOVA *F* (ρ = 0.9912, Top-10 J = 1.0000), and RFE (ρ = 0.9246) are highly consistent, while OOF XGBoost permutation shows lower full-vector rank correlation across splits (ρ = 0.3581, Top-10 J = 0.4478) as correlated descriptors trade intermediate ranks.
3. **Top-Ranked Feature Frequencies:** Across 10 splits under OOF XGBoost, core malignant nuclear indicators dominated the top ranks: *worst concave points* (100% in Top-10, mean rank 1.5), *worst texture* (100%, mean rank 2.5), *mean texture* (90%, mean rank 6.0), and *worst radius* (90%, mean rank 6.7).
4. **Classifier Sensitivity Across Five Rankers (Standard 5 Seeds, Malignant = Positive):** 3-qubit IBIP CNOT-Star achieved 96.49% (XGBoost OOF), 97.02% (Random Forest), 96.84% (Mutual Info), 95.26% (ANOVA *F*), and 96.84% (RFE), with ROC-AUC ≥ 0.9897 across all five rankers (Table 12).
5. **Deterministic Execution:** Enforced `n_jobs=1` and deterministic merge-sort tie-breaking (`kind='mergesort'`), verified bit-identical across repeated calls (exact order match, max score diff = 0.0).

---

### Comment 4
> *The authors acknowledge that the five-seed experiments are exploratory, but a stronger statistical framework is needed. Consider a statistical analysis based on paired out-of-fold predictions or an appropriate repeated-resampling procedure.*

**Response:** Implemented in `experiments/run_statistical_paired_resampling.py` and reported in **Section 2.9, Section 3.9, and Table 11** using exact expectation-level PSR gradients (`grad_mode='exact'`):
1. **Sample-Level Paired OOF Predictions (*N* = 569):** From 5-fold stratified CV on WDBC (Malignant = positive class), IBIP and sequential allocation both scored 97.19% accuracy (553/569 correct; Malignant sensitivity 95.28% vs. 94.81%; Benign specificity 98.32% vs. 98.60%; discordant errors 8 vs. 8, McNemar exact *p* = 1.0000). Sequential showed slightly lower mean sample Brier score (0.0225 vs. 0.0231, Wilcoxon *p* = 0.0104). Both significantly outperformed importance-blocking (95.43%, 543/569 correct; McNemar IBIP vs. blocked 15 vs. 5, *p* = 0.0414; Brier 0.0353, *p* < 0.0001).
2. **5×2 Cross-Validation Repeated Resampling:** Across 10 half-size folds, sequential averaged 97.79% ± 0.78% vs. 96.38% ± 1.08% (IBIP) and 94.69% ± 2.23% (blocked). Because Repetition 1 Fold 1 tied at 0.00%, Dietterich's *t*-test gave *t*(5) = 0.0000 (*p* = 1.0000); pooling across all 10 folds via Alpaydın's combined 5×2 CV *F*-test likewise did not reject the null hypothesis (*F*(10, 5) = 1.9489, *p* = 0.2390).

---

### Comment 5
> *Since the proposed method achieves mean accuracy below SVM and XGBoost, the practical advantage of the quantum-inspired approach over classical methods is unclear. The authors should clarify the specific methodological or computational motivation for the quantum-inspired approach.*

**Response:** Clarified candidly in **Section 1, Section 3.12 (Table 14), and Section 4.3**. We explicitly acknowledge that classical models remain superior in tabular training speed and accuracy, and that logistic regression already uses fewer parameters (31 vs. 40 for 3-qubit QIVC). Rather than claiming practical diagnostic superiority on CPU, the motivation for studying QIVCs is methodological: shallow QIVCs share the exact unitary parameterization, Euler gate structure, Pauli-*Z* readout, and parameter-shift training of near-term physical VQCs (*n* ≤ 3 qubits, four-gate depth) while scaling weights linearly as *O*(*D* + *n*) instead of storing training support vectors (3,008 scalars in RBF-SVM) or deep tree ensembles (916–2,880 nodes). They therefore provide an exact, shot-noise-free testbed for resolving feature-allocation and topology choices before hardware deployment, while enforcing matched classical comparisons to prevent overclaiming in biomedical QML.

---

### Comment 6
> *Parkinson's disease dataset: The observations were divided at the recording level rather than the patient level. Consequently, recordings from the same individual could appear in both training and test partitions. A subject-independent evaluation is necessary.*

**Response:** Resolved completely in `data/download_all_biomedical_data.py`, `src/dataset.py`, and `experiments/run_multi_biomedical_benchmarks.py`, and documented in **Section 2.8, Section 3.8, Table 10, and Figure 5**. Subject identifiers (`S01`–`S50`, 32 unique subject codes covering 24 PD patients and 8 controls across 195 recordings) were extracted from recording IDs, and evaluation now uses **5-fold stratified group cross-validation** (`StratifiedGroupKFold` grouped by `subject_id`) so zero recordings from the same subject appear in both training and test folds while every fold retains both classes. Removing subject leakage exposed large inter-subject variability and caused RBF-SVM ROC-AUC to drop from 0.915 in R1 to 0.6182 ± 0.2992 (specificity 28.3%), whereas QIVC models retained higher ROC-AUC (0.7212–0.8039), with sequential (81.76% ± 6.08%) and IBIP (80.36% ± 8.27%) exceeding importance-blocking (76.37% ± 9.70%; *p* = 0.387).

---

### Comment 7
> *Cleveland heart disease dataset: The six missing values were imputed using medians calculated on the complete dataset before splitting. This introduces information from the test partition into the preprocessing procedure.*

**Response:** Resolved completely in `data/download_all_biomedical_data.py` (`data/heart_disease.csv` now preserves all 6 missing values as `NaN`), `src/dataset.py` (`SimpleImputer(strategy='median')` is fitted strictly on `X_train` before transforming `X_test`), and documented in **Section 2.8, Section 3.8, Table 10, and Figure 5**. Under strictly in-train imputation across the 5 stratified seeds, sequential (81.64% ± 3.36%), random (80.66% ± 2.14%), and RBF-SVM (85.25% ± 2.32%) matched R1 virtually identically. Switching Cleveland ranking from full-train to noisy 5-fold internal OOF XGBoost on small *N* = 242 training splits lowered IBIP from 80.66% to 76.07% ± 3.77%, yet IBIP still exceeded importance-blocking (72.13% ± 6.96%, diff +3.93 points, *p* = 0.420) while sequential remained best overall.

---

### Comment 8
> *The classifier uses Superpositional Gradient Descent (SuperGD), with a fixed learning rate, interference parameter, and number of epochs. However, the manuscript does not sufficiently establish that the reported results are robust to the choice of optimizer and its hyperparameters. The following improvements are suggested: Compare SuperGD with conventional optimizers such as Adam and stochastic gradient descent. Validate the estimated gradients against automatic differentiation or finite-difference calculations. Provide convergence curves for representative configurations. Examine sensitivity to learning rate and interference strength. Report parameter initialization procedures and optimization variability.*

**Response:** Addressed across all five sub-points in **Section 2.6, Table 2, Section 3.11, Table 13, and Figure 6**:
1. **Gradient Validation vs. Central Finite Differences (ε = 10^{−6}):** Implemented expectation-level exact PSR gradients (`grad_mode='exact'`, accounting analytically for readout weights β, sigmoid link, and *R*_{z}(*v*_{q})-*Z*_{q} commutation), achieving maximum absolute error 1.93e-10 and cosine similarity 1.000000 across all 40 parameters, while quantifying R1's sigmoid-shift estimator (`grad_mode='approx'`, max error 0.105, cosine similarity 0.9545).
2. **Optimizer Comparison (Table 13):** Across the standard 5 WDBC seeds (Malignant = positive), SuperGD (exact: 97.37% ± 1.75% seq. / 96.49% ± 1.07% IBIP), R1 SuperGD (shift est.: 97.37% / 95.61%), standard SGD (97.37% / 96.67%), and Adam (97.72% / 95.79%) converged to consistent accuracy, confirming neither the sequential advantage nor QIVC performance is an artifact of SuperGD.
3. **Convergence Curves (Figure 6):** Epoch-by-epoch training BCE loss and held-out test accuracy (mean ± 1 SD across 5 seeds) show smooth convergence, with Adam converging fastest in epochs 1–10 and SGD/SuperGD reaching nearly indistinguishable final optima.
4. **Learning Rate & Interference Sweep:** Across the 25-point grid η ∈ {0.001, 0.005, 0.01, 0.05, 0.1} × λ ∈ {0.0, 0.25, 0.5, 0.75, 1.0} on split 42, accuracy stayed stable between 95.61% and 97.37% throughout η ∈ [0.001, 0.01] and λ ∈ [0.0, 0.75], degrading only at excessive η ≥ 0.05 or λ = 1.0 (lowest 89.47% at η = 0.001, λ = 1.0).
5. **Parameter Initialization & Optimization Variability (Section 2.6, Table 2, Section 3.11):** Documented exact initialization (*W*_{q,j} ~ 𝒩(0, 1/*d*_{q}), *e*_{q}, *v*_{q}, β_{q} ~ 𝒩(0, 0.1^{2}), *b* = 0). Fixing split 42 across 10 independent parameter initializations gave narrow variability (96.58% ± 0.65% SuperGD; 97.02% ± 0.74% Adam; 96.58% ± 0.50% SGD; all 95.61%–97.37%).

---

### Comment 9
> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the available evidence is insufficient to support a broad conclusion about the role of entanglement.*

**Response:** Revised **Abstract, Section 1, Section 4.2, and Section 5**. We now state explicitly that expressive power arises jointly from non-linear feature projections, single-qubit Euler rotations (*R*_{y}, *R*_{z}), and two-qubit entangling gates [18,20,21]; explain why uncoupled local rotations already perform well on nearly linearly separable cytological descriptors like WDBC while CNOT coupling provides a modest coordination trend under domain-aligned sequential allocation; and explicitly restrict our null finding to single-layer *n* ∈ {2, 3} circuits without generalizing to deeper multi-layer ansätze or higher qubit counts.

---

### Comment 10
> *The paper does not report training time, parameter counts, or computational complexity for the different architectures.*

**Response:** Added **Section 3.12 and Table 14** (plus timing summary in **Section 4.4**) reporting exact trainable parameters / stored scalars / tree nodes, single-threaded wall-clock training runtime, per-sample inference latency (mean ± SD μs across 1,000 calls), and Big-*O* training and inference complexity across all eight evaluated models on WDBC split 42: 2-qubit QIVC (37 params, 39.30 s train, 150.2 μs infer), 3-qubit QIVC (40 params, 90.44 s, 229.2 μs), Logistic Regression (31 params, 0.0154 s), Ridge (31 params, 0.0069 s), Linear SVM (31 params, 0.0183 s), RBF-SVM (3008 scalars / 97 SVs, 0.0268 s, 287.4 μs), XGBoost (916 nodes, 2.97 s, 484.9 μs), and Random Forest (2880 nodes, 0.30 s).
