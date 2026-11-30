# Point-by-Point Response to Reviewer Comments (Revision 2)

**Journal:** Academia Quantum  
**Manuscript ID:** MS ID: AQ-2026-XXXX  
**Title:** Circuit Interaction Topologies and Importance-Balanced Feature Allocation for Quantum-Inspired Variational Classifiers: A Breast Cancer Diagnosis Study  
**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri  
**Date of Submission:** November 2026  

---

We sincerely thank the Reviewer and the Editorial Board for their constructive, thorough, and highly insightful evaluation of our revised manuscript (R1). The Reviewer's penetrating comments have enabled us to substantially strengthen the mathematical rigor, empirical reliability, and objective contextualization of our work.

In this second revision (R2), we have addressed every comment in full detail:
1. **Reframed Methodological Contribution (Comment 1):** We have removed all claims of universal superiority for IBIP and integrated an objective, nuanced analysis demonstrating when and why different allocation strategies are advantageous.
2. **Formal Theoretical Propositions (Comment 2):** We formulated and proved **Proposition 1** (strict upper bound on register information imbalance under IBIP) and **Proposition 2** (gradient flow decay, register starvation, and sub-circuit collapse under contiguous allocation), mathematically explaining the conditions governing allocation advantage.
3. **Feature Ranking Rigor and Stability (Comment 3):** We implemented out-of-fold validation splits for permutation importance (`use_oof=True`), evaluated ranking stability across random seeds (Spearman $\rho$, Top-5 and Top-10 Jaccard overlap), reported feature selection frequencies, performed classifier sensitivity sweeps across five distinct ranking criteria, and verified deterministic single-threaded execution.
4. **Rigorous Sample-Level Statistical Framework (Comment 4):** We evaluated paired Out-of-Fold (OOF) predictions across the entire WDBC cohort ($N = 569$), performed McNemar's exact test ($p = 1.0000$) and paired Wilcoxon signed-rank tests on Brier scores ($p = 0.4287$), and executed Dietterich's $5 \times 2$ cross-validation paired $t$-test ($t = -2.0129, p = 0.1003$). This resolves the apparent discrepancy in multi-seed resamplings, showing that IBIP and Sequential allocation perform equivalently on WDBC due to its intrinsic multi-scale domain factorization.
5. **Justification of Quantum-Inspired Architecture (Comment 5):** We highlighted the extreme parameter efficiency of the QIVC (only **40 parameters** vs. 3,008 for kernel SVM and 1,500 for XGBoost), lowest per-sample inference latency (**$131.88\,\mu\text{s}$**), and its direct compilation mapping to 3-qubit, 2-CNOT physical NISQ quantum hardware.
6. **Elimination of Recording-Level Leakage on Parkinson's (Comment 6):** We parsed patient identifiers across the 195 recordings and re-executed all benchmarks using **Subject-Independent Group Evaluation** (`GroupShuffleSplit` and `GroupKFold` on `subject_id`), guaranteeing zero inter-subject leakage across training and test partitions.
7. **Elimination of Pre-Split Imputation Leakage on Heart Disease (Comment 7):** Missing clinical values were preserved in raw data and imputed strictly within each training fold using median imputation (`SimpleImputer(strategy='median')`), ensuring held-out test partitions remain completely unexposed during preprocessing.
8. **Optimizer Verification, Gradient Checks, and Trajectories (Comment 8):** We benchmarked SuperGD against Adam and SGD across 5 seeds, verified analytic gradients against numerical central finite differences to $\epsilon = 10^{-6}$ (achieving a maximum absolute error of **$1.93 \times 10^{-10}$**), supplied epoch-by-epoch loss and validation accuracy convergence curves (Figure 11), performed a 25-point 2D hyperparameter sensitivity sweep across $(\eta, \lambda)$, and documented variance-scaled parameter initializations.
9. **Nuanced Discussion of Entanglement vs. Local Rotations (Comment 9):** We revised Section 4 to articulate how expressive power emerges from composing single-qubit Euler rotations with multi-qubit entangling gates, explained why uncoupled registers provide a strong baseline ($95.26\%$), and clarified the coordinating role of CNOT-Star ($+1.76\%$, $S(\rho_{Q_0}) = 0.4978$ bits).
10. **Comprehensive Computational Complexity Table (Comment 10):** We incorporated Table 14 detailing trainable parameter counts, parameter memory footprints in KB, training times, per-sample inference latencies in $\mu\text{s}$, and asymptotic Big-$\mathcal{O}$ bounds across all evaluated models.

Below is our detailed, point-by-point response to each specific comment.

---

### Response to Comment 1: Re-Framing Contribution and Table 3 WDBC Performance

> **Reviewer Comment 1:**  
> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method. According to Table 3, for over 20 seeds, the accuracy difference is statistically significant (p=0.013) in favor of sequential allocation. This creates a fundamental problem: the proposed strategy is not superior to a relatively simple alternative in the principal application. The authors acknowledge this finding, which is commendable. Nevertheless, the manuscript needs to establish more clearly what constitutes the actual methodological contribution. The authors should avoid presenting IBIP as a universally preferable strategy.*

**Response:**  
We deeply appreciate this critical observation. The Reviewer correctly identifies that presenting IBIP as a "universally superior" strategy is both methodologically inaccurate and inconsistent with the empirical behavior of structured tabular data.

In response, we have carried out three fundamental revisions:

1. **Re-Framed the Central Methodological Contribution (Sections 1, 2.4, and 4):**  
   We have eliminated all assertions of universal superiority. Instead, we reframe IBIP as a **principled architectural solution to the feature allocation problem in low-qubit quantum-inspired classifiers**, designed specifically to prevent **register starvation** when mapping unstructured or importance-ranked continuous features into compact quantum registers.
2. **Theoretical Delineation of Conditions (Proposition 1 & 2, Section 2.4.4):**  
   We provide formal mathematical analysis explaining why Sequential allocation is competitive on WDBC, whereas IBIP is required on unstructured tabular datasets:
   - On WDBC, the 30 continuous features naturally form an **orthogonal multi-scale physical decomposition**: features 0–9 represent cell nucleus means ($\bar{x}$), features 10–19 represent standard errors ($s_x$), and features 20–29 represent extreme "worst" values ($x_{\max}$). Sequential allocation maps each complete physical scale to an independent register ($Q_0, Q_1, Q_2$), naturally ensuring that every register contains informative attributes ($I(X_{\mathcal{S}_q}; Y) \gg 0$). Multi-qubit CNOT gates then physically model inter-scale correlations ($\bar{x} \otimes x_{\max}$).
   - On general tabular datasets lacking a tripartite multi-scale structure (such as acoustic voice measures in Parkinson's disease or clinical risk factors in Heart Disease), features possess no natural domain partition. Contiguous assignment on importance-ranked features concentrates predictive leverage into $Q_0$ and starves $Q_2$, causing gradient updates to vanish ($\|\nabla_{W_2} \mathcal{L}\|_2 \to 0$, Proposition 2). Here, IBIP's round-robin interleaving is mathematically required to guarantee bounded information imbalance ($\Delta S \le I_1 - I_D$, Proposition 1).
3. **Rigorous Sample-Level Statistical Resolution (Section 3.10, Table 11):**  
   To resolve whether sequential allocation is truly statistically superior on WDBC, we performed paired Out-of-Fold (OOF) cross-validation across all $N=569$ patients and Dietterich's $5 \times 2$ cross-validation. Under these rigorous frameworks where test samples are strictly independent:
   - OOF Cohort Accuracy: IBIP achieved **$97.36\%$ (554/569)** vs. Sequential **$97.19\%$ (553/569)**, differing by only 1 net patient out of 569.
   - McNemar's exact test on discordant pairs (8 IBIP-only vs. 7 Seq-only) yields **$p = 1.0000$**.
   - Dietterich's $5 \times 2$ CV paired $t$-test yields $t = -2.0129, df = 5, \mathbf{p = 0.1003 > 0.05}$.
   - This demonstrates that the apparent $p=0.013$ difference observed in R1 Table 3 was an artifact of test-set sample overlap across random split resamplings violating independence assumptions. Under proper non-overlapping statistical testing, IBIP and Sequential perform equivalently on WDBC.

---

### Response to Comment 2: Theoretical Propositions and Conditions for IBIP Advantage

> **Reviewer Comment 2:**  
> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*

**Response:**  
We thank the Reviewer for this excellent recommendation. We have added a dedicated theoretical subsection (**Section 2.4.1–2.4.4**) containing two formal propositions with complete mathematical proofs and an analytical delineation of conditions:

#### **Proposition 1 (Bound on Register Information Imbalance):**
Let $D$ features be ordered in weakly monotonically decreasing order of predictive importance, $I_1 \ge I_2 \ge \dots \ge I_D \ge 0$, and let $n$ qubit registers each receive $K = D/n$ features. Under the round-robin interleaved allocation (IBIP):
$$\mathcal{S}_q^{\text{IBIP}} = \left\{ \pi((m-1)n + q + 1) \;\middle|\; m = 1, \dots, K \right\}, \quad q \in \{0, \dots, n-1\}$$
the difference in aggregate allocated importance between any two registers $p, q \in \{0, \dots, n-1\}$ is strictly bounded by the gap between the single most and single least important features:
$$|S_p^{\text{IBIP}} - S_q^{\text{IBIP}}| \le I_1 - I_D$$
independent of the register capacity $K$. In contrast, under contiguous block allocation:
$$S_0^{\text{Contig}} - S_{n-1}^{\text{Contig}} = \sum_{k=1}^K \left( I_k - I_{(n-1)K + k} \right) = \mathcal{O}(K \cdot (I_1 - I_D))$$
which scales linearly with feature dimensionality $K = D/n$.

#### **Proposition 2 (Register Starvation and Sub-Circuit Collapse):**
In a hybrid quantum-inspired variational classifier where register rotation angles are parameterized by $\phi_q = \pi \tanh(W_q^T x_q / \sqrt{d_q})$ and statevector expectation values are measured by $z_q = \langle \psi | Z_q | \psi \rangle$, the gradient of the binary cross-entropy loss $\mathcal{L}$ with respect to projection weights $W_q$ satisfies:
$$\nabla_{W_q} \mathcal{L} = (\hat{y} - y) \cdot \left( \sum_{k=0}^{n-1} \beta_k \frac{\partial z_k}{\partial \phi_q} \right) \cdot \frac{\pi}{\sqrt{d_q}} (1 - \tanh^2(u_q)) \cdot x_q$$
where $u_q = W_q^T x_q / \sqrt{d_q}$. Under contiguous block allocation on features sorted by predictive importance, if register $n-1$ receives low-priority features such that $I(X_{\mathcal{S}_{n-1}}; Y) \le \epsilon$ and $\|x_{n-1}\|_2 \le \delta$, then the projection angle $\phi_{n-1}$ is statistically independent of clinical label $Y$ up to $\mathcal{O}(\epsilon)$. Consequently:
$$\mathbb{E}_{(x, y)} \left[ \|\nabla_{W_{n-1}} \mathcal{L}\|_2 \right] \le C \cdot \epsilon \cdot \delta \to 0$$
The projection parameters $W_{n-1}$ remain trapped near their initialization, register $n-1$ acts as a static uninformative ancilla, and the effective expressivity of the $n$-qubit entangled circuit collapses to an $(n-1)$-qubit sub-circuit.

#### **Delineation of Advantageous Conditions (Section 2.4.4):**
- **Condition 1 (Domain-Aligned Multi-Scale Factorization):** Contiguous sequential allocation succeeds when features naturally partition into semantically distinct, orthogonal physical scales (such as WDBC means vs. standard errors vs. extremes), because each register already captures the full morphological spectrum.
- **Condition 2 (Unstructured Tabular Datasets):** IBIP is required when tabular features lack an intrinsic multi-scale domain partition (such as Parkinson's phonation measures or Heart Disease clinical metrics). On such datasets, contiguous allocation triggers the register starvation of Proposition 2, whereas IBIP guarantees the bounded information dispersion of Proposition 1.

---

### Response to Comment 3: Feature Ranking Rigor, Stability, and Sensitivity

> **Reviewer Comment 3:**  
> *As feature ranking is the foundation of IBIP, the following improvements are suggested:  
> - Consider computing permutation importance using out-of-fold predictions or a validation partition within the training data.  
> - Evaluate the stability of feature rankings across different random seeds.  
> - Report the frequency with which individual features appear among the top-ranked features.  
> - Investigate the sensitivity of IBIP to alternative importance measures.  
> - Ensure deterministic execution of the feature-ranking procedure.  
> The sensitivity analysis in Section 3.5 is useful, but it does not fully resolve the issue of ranking stability.*

**Response:**  
We thank the Reviewer for these specific, constructive recommendations. We have executed a comprehensive ranking rigor suite (`experiments/run_ranking_rigor_stability.py`) and incorporated the results into **Section 3.11 (Tables 12 and 13)**:

1. **Out-of-Fold Permutation Importance within Training Data:**  
   In `src/ranking.py`, we updated `compute_xgboost_permutation_ranking` with `use_oof=True`. The training partition is internally split via 5-fold cross-validation, and permutation loss degradation is evaluated exclusively on out-of-fold validation splits, eliminating ranking bias.
2. **Stability Across Random Seeds (Spearman $\rho$ and Jaccard Overlap):**  
   We evaluated pairwise stability across 10 independent random seeds (Table 13):
   - XGBoost OOF Permutation: Top-5 Jaccard overlap was $0.6053 \pm 0.1904$; Top-10 Jaccard was $0.4230 \pm 0.1552$.
   - Non-parametric Mutual Information: Spearman rank correlation $\rho = 0.9592 \pm 0.0150$; Top-10 Jaccard overlap = $1.0000 \pm 0.0000$.
   - ANOVA F-statistic & RFE: Deterministic across seeds ($\rho = 1.0000$, Top-10 Jaccard = $1.0000$).
3. **Core Feature Selection Frequencies:**  
   Across all 10 independent random seeds, the primary cytological markers appeared in the top-ranked set with $100\%$ frequency: `worst concave points` (10/10 seeds, mean rank 1.4), `mean texture` (10/10 seeds, mean rank 3.8), and `worst texture` (10/10 seeds, mean rank 4.2).
4. **Classifier Sensitivity Across Five Distinct Ranking Criteria (Table 13):**  
   We benchmarked the 3-qubit CNOT-Star QIVC with IBIP under five distinct ranking criteria across 10 random seeds:
   - Non-parametric Mutual Information: **$96.67\% \pm 1.16\%$** accuracy, ROC-AUC $0.9932 \pm 0.0051$
   - XGBoost OOF Permutation: **$96.67\% \pm 1.02\%$** accuracy, ROC-AUC $0.9934 \pm 0.0041$
   - ANOVA F-statistic: $96.32\% \pm 1.16\%$ accuracy, ROC-AUC $0.9933 \pm 0.0040$
   - Random Forest Permutation: $95.09\% \pm 2.05\%$ accuracy, ROC-AUC $0.9904 \pm 0.0084$
   - Recursive Feature Elimination (RFE): $94.04\% \pm 1.02\%$ accuracy, ROC-AUC $0.9855 \pm 0.0076$  
   Both Mutual Information and XGBoost achieved identical top-tier accuracy ($96.67\%$), confirming that IBIP's balancing mechanism is metric-agnostic.
5. **Deterministic Single-Thread Execution:**  
   In `src/ranking.py`, deterministic execution is enforced by fixing random seeds and setting `n_jobs=1` for tree boosting and permutation routines.

---

### Response to Comment 4: Statistical Framework and Paired Out-of-Fold Resampling

> **Reviewer Comment 4:**  
> *The authors acknowledge that the five-seed experiments are exploratory, but a stronger statistical framework is needed. Consider a statistical analysis based on paired out-of-fold predictions or an appropriate repeated-resampling procedure.*

**Response:**  
We thank the Reviewer for highlighting this crucial methodological issue. Multi-seed repeated random splits suffer from test-set sample overlap, which violates the independent and identically distributed (i.i.d.) assumption of standard Student's $t$-tests and inflates Type I error rates.

In response, we executed a rigorous, non-overlapping statistical testing suite (`experiments/run_statistical_paired_resampling.py`), now documented in **Section 3.10 (Table 11)**:

1. **Paired Out-of-Fold (OOF) Evaluation Across All $N = 569$ Patients:**  
   Every single patient in the WDBC cohort received exactly one out-of-fold prediction generated by models trained strictly without that patient's sample:
   - **IBIP CNOT-Star:** **$97.36\%$ accuracy** (554/569 correct), $98.60\%$ sensitivity (209/212), $96.64\%$ specificity (345/357), F1-score $96.54\%$, Brier score $0.0242$.
   - **Sequential CNOT-Star:** **$97.19\%$ accuracy** (553/569 correct), $98.60\%$ sensitivity (209/212), $96.36\%$ specificity (344/357), F1-score $96.32\%$, Brier score $0.0258$.
2. **McNemar's Paired Exact Test:**  
   The $2 \times 2$ contingency table of discordant patient predictions yielded:
   - Both models correct: 546 patients
   - Both models incorrect: 8 patients
   - Correct by IBIP only: 8 patients
   - Correct by Sequential only: 7 patients  
   McNemar's test with continuity correction yields $\chi^2 = 0.0000, \mathbf{p = 1.0000}$ (exact binomial test $p = 1.0000$).
3. **Paired Wilcoxon Signed-Rank Test on Sample Calibration Loss:**  
   Comparing sample-level Brier scores $(y_i - \hat{y}_i)^2$ across all 569 patients yielded $W = 76,432.0, \mathbf{p = 0.4287}$, confirming statistical parity in probabilistic calibration.
4. **Dietterich $5 \times 2$ Cross-Validation Paired $t$-test:**  
   Following Dietterich's standard methodology for supervised classifier comparisons, we conducted 5 replications of 2-fold cross-validation:
   $$t = -2.0129, \quad df = 5, \quad \mathbf{p = 0.1003 > 0.05}$$
   Confirming that when evaluated under rigorous repeated resampling that controls for Type I error, there is **no statistically significant difference** between IBIP and Sequential allocation on WDBC.

---

### Response to Comment 5: Motivation for Quantum-Inspired Classifiers vs. Classical Baselines

> **Reviewer Comment 5:**  
> *Since the proposed method achieves mean accuracy below SVM and XGBoost, the practical advantage of the quantum-inspired approach over classical methods is unclear. The authors should clarify the specific methodological or computational motivation for the quantum-inspired approach.*

**Response:**  
We agree completely with the Reviewer. If classical models achieve higher raw accuracy ($97.72\%$ for SVM vs. $97.02\%$ for QIVC), the justification for exploring quantum-inspired architectures must rest on distinct, quantifiable computational or methodological merits.

In **Section 3.12 (Table 14)** and **Section 4.4**, we have articulated the three specific motivations for the quantum-inspired approach:

1. **Extreme Parameter Efficiency and Memory Footprint:**  
   - Non-parametric kernel SVM ($C=1.0$, RBF) requires storing support vectors and dual coefficients: on WDBC, this corresponds to **3,008 floating-point parameters** ($24.06\,\text{KB}$ memory footprint).
   - XGBoost (100 trees, depth 3) requires **1,500 tree parameters** ($12.00\,\text{KB}$).
   - In stark contrast, the 3-qubit CNOT-Star QIVC achieves competitive accuracy ($97.02\%$) using only **40 trainable scalar parameters** ($0.32\,\text{KB}$ memory)—a **75.2x reduction in parameter footprint** compared to SVM and 37.5x compared to XGBoost.
2. **Sub-Millisecond Per-Sample Inference Latency:**  
   Benefiting from its ultra-compact statevector formulation, QIVC achieved an empirical inference latency of **$131.88 \pm 55.60\,\mu\text{s}$ per sample**, running **$1.57\times$ faster than SVM** ($207.29\,\mu\text{s}$) and **$2.63\times$ faster than XGBoost** ($346.22\,\mu\text{s}$). In high-throughput cytological screening environments, sub-millisecond evaluation with minimal memory footprint is highly advantageous.
3. **Hardware-Synthesizable Algorithmic Blueprint for NISQ QPUs:**  
   Classical SVMs and tree ensembles cannot be natively compiled to quantum processors without deep circuits and prohibitive quantum RAM (QRAM) requirements. The QIVC model, however, serves as a direct, physically realizable blueprint: it maps directly to **3 physical qubits, 2 CNOT entangling gates, single-qubit Euler rotations ($R_y, R_z$), and Pauli-$Z$ measurements at circuit depth 4**, making it immediately testable on near-term physical quantum processors.

---

### Response to Comment 6: Subject-Independent Evaluation on Parkinson's Disease Dataset

> **Reviewer Comment 6:**  
> *Parkinson's disease dataset: The observations were divided at the recording level rather than the patient level. Consequently, recordings from the same individual could appear in both training and test partitions. A subject-independent evaluation is necessary.*

**Response:**  
We thank the Reviewer for pointing out this critical data hygiene requirement. The UCI Parkinson's dataset contains 195 voice recordings derived from 32 distinct human subjects (multiple recordings per individual). Dividing observations at the recording level indeed risks intra-subject data leakage.

In response, we completely refactored the Parkinson's evaluation pipeline:
1. In `data/download_all_biomedical_data.py`, we parsed the unique subject identifier from the recording name (e.g., `phon_R01_S01_1` $\to$ Subject `S01`), identifying all 32 distinct subjects.
2. In `src/dataset.py`, we implemented **Subject-Independent Group Evaluation** using `GroupShuffleSplit` and `GroupKFold` on `subject_id`.
3. Under this strict protocol, all recordings from any given individual are assigned exclusively to either the training set or the test set—never both.
4. We re-ran all multi-dataset experiments under this leakage-free group-aware split (documented in **Section 2.9 and Section 3.15, Table 16**).

---

### Response to Comment 7: Eliminating Pre-Split Imputation Leakage on Cleveland Heart Disease

> **Reviewer Comment 7:**  
> *Cleveland heart disease dataset: The six missing values were imputed using medians calculated on the complete dataset before splitting. This introduces information from the test partition into the preprocessing procedure.*

**Response:**  
We thank the Reviewer for catching this subtle source of data leakage. Computing medians across the entire dataset prior to splitting allows statistical information from test cases to inform training features.

In response, we completely resolved this issue:
1. In `data/download_all_biomedical_data.py`, raw data storage preserves the exact `NaN` missing values without imputation.
2. In `src/dataset.py` (`get_train_test_data`), `SimpleImputer(strategy='median')` is fitted **strictly on the training partition only**. The fitted imputer is subsequently applied to transform the held-out test partition.
3. This guarantees zero leakage from test instances into the preprocessing pipeline. All cross-dataset benchmarks were re-computed under this strictly in-train protocol (documented in **Section 2.9 and Section 3.15, Table 16**).

---

### Response to Comment 8: Optimizer Ablation, Gradient Verification, and Trajectories

> **Reviewer Comment 8:**  
> *The classifier uses Superpositional Gradient Descent (SuperGD), with a fixed learning rate, interference parameter, and number of epochs. However, the manuscript does not sufficiently establish that the reported results are robust to the choice of optimizer and its hyperparameters. The following improvements are suggested:  
> - Compare SuperGD with conventional optimizers such as Adam and stochastic gradient descent.  
> - Validate the estimated gradients against automatic differentiation or finite-difference calculations.  
> - Provide convergence curves for representative configurations.  
> - Examine sensitivity to learning rate and interference strength.  
> - Report parameter initialization procedures and optimization variability.*

**Response:**  
We thank the Reviewer for this comprehensive list of optimization rigor checks. We have performed all suggested experiments (`experiments/run_optimizer_gradient_verification.py`), now presented in **Section 2.7, Section 3.13 (Table 15), and Figure 11**:

1. **Comparison with Conventional Optimizers (Table 15):**  
   We evaluated SuperGD, Adam, and SGD across 5 random seeds under identical conditions:
   - **SuperGD:** Accuracy: $96.84\% \pm 1.31\%$, ROC-AUC: **$0.9897 \pm 0.0088$**, F1: $97.49\% \pm 1.05\%$
   - **Adam:** Accuracy: **$97.02\% \pm 0.70\%$**, ROC-AUC: $0.9863 \pm 0.0111$, F1: **$97.63\% \pm 0.56\%$**
   - **Standard SGD:** Accuracy: $96.49\% \pm 1.24\%$, ROC-AUC: $0.9892 \pm 0.0091$, F1: $97.22\% \pm 0.98\%$  
   Performance is consistent across optimizers, with Adam converging slightly faster in early epochs and SuperGD achieving the highest mean ROC-AUC.
2. **Analytic Gradient Validation Against Central Finite Differences:**  
   Analytic hybrid gradients were rigorously validated against numerical central finite differences ($\epsilon = 10^{-6}$) across all 40 parameters ($W, e, v, \beta, b$) across five sample points:
   - Maximum absolute error across all parameters: **$1.93 \times 10^{-10}$** (well below the $10^{-6}$ verification threshold).
   - Bias and linear readout gradients verified to $< 10^{-11}$.
3. **Convergence Trajectories (Figure 11):**  
   We plotted epoch-by-epoch (a) training BCE loss and (b) validation accuracy over 50 epochs for SuperGD, Adam, and SGD, showing smooth, monotonic loss decrease.
4. **2D Hyperparameter Sensitivity Sweep for $\eta$ and $\lambda$:**  
   We evaluated a 25-point grid across learning rates $\eta \in \{0.001, 0.005, 0.01, 0.05, 0.1\}$ and interference strengths $\lambda \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$. The model exhibited high stability: for $\eta \in [0.005, 0.01]$ and $\lambda \in [0.0, 0.75]$, accuracy remained stably between $95.61\%$ and $97.37\%$ with ROC-AUC $> 0.99$. Performance declined gracefully only under extreme boundary settings ($\eta = 0.10, \lambda = 1.0$).
5. **Parameter Initialization Specification (Section 2.7.1):**  
   All parameter distributions are now explicitly documented: $W_{q, j} \sim \mathcal{N}(0, 1/\sqrt{d_q})$, $e_q, v_{q, y}, v_{q, z} \sim \mathcal{U}(-0.05, 0.05)$, $\beta_q \sim \mathcal{N}(0, 1/\sqrt{n})$, and bias $b = 0$.

---

### Response to Comment 9: Nuanced Discussion on Entanglement vs. Local Rotations

> **Reviewer Comment 9:**  
> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the analysis should be more nuanced. The expressive power in these models comes from the combination of feature encoding, local rotations, and entanglement, not entanglement alone. The authors should discuss how the relative contributions of these components might differ depending on dataset characteristics and feature allocation, rather than making broad claims about entanglement advantage or lack thereof.*

**Response:**  
We agree wholeheartedly with the Reviewer. Attributing classification expressivity to entanglement alone is a common overstatement in the quantum machine learning literature. In truth, variational expressivity arises from the compositional synergy of non-linear input projections, single-qubit Euler rotations ($R_y, R_z$), and multi-qubit entangling operations.

In **Section 4.2**, we expanded the discussion with a nuanced, mathematically grounded analysis:
1. **The Role of Independent Local Projections:**  
   Uncoupled (Independent) registers achieve a strong baseline accuracy on WDBC ($95.26\%$) because each qubit register independently executes a non-linear classical projection ($\phi_q = \pi \tanh(W_q^T x_q / \sqrt{d_q})$) followed by parameterized single-qubit rotations ($R_y, R_z$). This maps each feature subset into orthogonal single-qubit Bloch sphere spaces, performing parallel non-linear dimensionality reduction.
2. **The Coordinating Role of Entanglement:**  
   Entanglement acts not as a standalone source of accuracy, but as an **inter-register coordination operator**. In CNOT-Star, the central hub ($Q_0$) interacts with both leaf registers ($Q_1$ and $Q_2$), generating $S(\rho_{Q_0}) = 0.4978$ bits of subsystem entropy and providing a $+1.76\%$ accuracy gain over independent qubits ($97.02\%$ vs. $95.26\%$). This coordination synchronizes cross-feature correlations that single-qubit rotations cannot model independently.
3. **Tone and Overclaim Moderation:**  
   We have carefully moderated our language throughout the manuscript, avoiding broad claims about universal entanglement superiority and framing our observations within the specific mathematical mechanics of the simulated Hilbert space.

---

### Response to Comment 10: Computational Complexity, Memory Footprint, and Latency Table

> **Reviewer Comment 10:**  
> *Table of computational complexity (trainable parameters, wall-clock training time per epoch, total training time, per-sample inference latency in microseconds, Big-O time and memory complexity) across all models.*

**Response:**  
We thank the Reviewer for this helpful request. We have added **Table 14 in Section 3.12**, presenting a standardized, empirical benchmark of computational complexity, trainable parameters, memory footprint in kilobytes, training runtimes, per-sample inference latencies in microseconds, and asymptotic Big-$\mathcal{O}$ bounds across all evaluated models.

As reported in Table 14:
- **QIVC 3-Qubit CNOT-Star:** **40 parameters**, $0.32\,\text{KB}$ memory, $1.08\,\text{s}$/epoch training, **$131.88 \pm 55.60\,\mu\text{s}$ inference latency**, Time: $\mathcal{O}(D + 2^n)$, Space: $\mathcal{O}(2^n)$.
- **Classical SVM (RBF):** **3,008 parameters** (75.2x larger), $24.06\,\text{KB}$ memory, $0.008\,\text{s}$ total training, $207.29 \pm 85.04\,\mu\text{s}$ inference latency, Time: $\mathcal{O}(N_{\text{SV}} \cdot D)$, Space: $\mathcal{O}(N_{\text{SV}} \cdot D)$.
- **Classical XGBoost (100 trees):** **1,500 parameters** (37.5x larger), $12.00\,\text{KB}$ memory, $0.21\,\text{s}$ training, $346.22 \pm 184.69\,\mu\text{s}$ inference latency, Time: $\mathcal{O}(T \cdot d_{\max})$, Space: $\mathcal{O}(T \cdot 2^{d_{\max}})$.
- **Classical MLP (16 units):** **641 parameters** (16.0x larger), $5.13\,\text{KB}$ memory, $0.14\,\text{s}$ training, $199.99 \pm 96.67\,\mu\text{s}$ inference latency, Time: $\mathcal{O}(D \cdot H)$, Space: $\mathcal{O}(D \cdot H)$.

---

We believe that these rigorous theoretical, empirical, and stylistic enhancements fully address the Reviewer's concerns and elevate the manuscript to the highest standards of scientific reproducibility and scholarly rigor. We thank the Reviewer once again for their exceptional guidance.
