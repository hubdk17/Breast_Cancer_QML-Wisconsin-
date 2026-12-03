# Response to the Reviewer (Second Revision)

**Journal:** Academia Quantum  
**Manuscript:** Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis  
**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri

Dear Reviewer,

Thank you for this second careful review. Your comments led us to rebuild the experimental pipeline rather than add analyses on top of the old one. Below we answer each comment and point to where the change appears; page numbers refer to the clean revised manuscript. In the marked copy, sections that were rewritten substantially carry the note "[This section has been edited substantially.]" under their headings, and smaller changes elsewhere are highlighted in yellow.

**A change that affects several answers.** To address Comments 3, 4 and 8 together, every number in the manuscript was regenerated with one deterministic pipeline: the feature ranking is computed out of fold within each training partition and runs single-threaded, the gradients are exact parameter-shift gradients on the expectation values, and every comparison uses matched splits. The pipeline produced 1746 model fits plus the classical baselines, and every table and figure is computed from the stored fits by a single script (Section 2.10, p. 9). As a reproducibility check, 328 fits were run independently on two machines with different operating systems. For all 303 fits with learning rates up to 0.03, which include every configuration of the main analyses, accuracies were identical and predicted probabilities differed by at most 1.9 × 10⁻¹². Only at the unstable learning rate η = 0.1 did rounding differences grow during training (18 of 25 fits); the manuscript states this.

One consequence matters for Comment 1. Under the corrected pipeline, the 20-seed difference between IBIP and sequential allocation with the primary CNOT-Star circuit is **no longer significant** (−0.22 points, 95% CI [−1.08, +0.64], p = 0.601; previously −1.05 points, p = 0.013). We report this openly and do not use it to argue that IBIP is better.

---

### Comment 1
> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method... The authors should avoid presenting IBIP as a universally preferable strategy.*

**Response.** We agree, and the revised manuscript no longer presents IBIP as a preferable strategy. The contribution is now stated as (i) a formal account of how allocation enters this model class (Section 2.6, pp. 6–7); (ii) controlled evidence that interleaving protects against concentrating the top-ranked features on one qubit; and (iii) evidence that interleaving does **not** outperform an allocation that follows a natural feature grouping. The Abstract, Introduction (p. 2), Section 4.1 (p. 16) and Conclusions (p. 18) say so explicitly.

The WDBC results now read as follows (Tables 3 and 4, p. 10; Figure 3, p. 10).

- **IBIP vs. sequential (CNOT-Star).** No significant difference in any scheme: 5 seeds −1.58 points (p = 0.137); 20 seeds −0.22 (p = 0.601); 5 × 5 cross-validation −0.71 (corrected p = 0.423); sample-level McNemar p = 0.18–0.80. Sequential allocation had a lower Brier score in all five repetitions (Wilcoxon p ≤ 0.039).
- **IBIP vs. importance-blocked (CNOT-Star).** IBIP was more accurate: +1.36 points over 20 seeds (p = 0.010); +1.79 in cross-validation (corrected p = 0.094); fewer errors in all five out-of-fold repetitions.
- **Dependence on the circuit (new).** With uncoupled qubits, IBIP was nominally the most accurate allocation over 20 seeds (97.81%; +0.53 vs. sequential, p = 0.049 unadjusted), but this margin would not survive multiplicity correction and is described as indicative only (Section 3.2, p. 10). The manuscript therefore concludes that neither allocation is uniformly better.

### Comment 2
> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*

**Response.** We added Section 2.6, "Theoretical Analysis of Feature Allocation" (pp. 6–7), with three propositions and their proofs or proof sketches.

- **Proposition 1 (single-projection bottleneck).** Each qubit receives its features only through one scalar projection. For uncoupled qubits, z~q~ = A~q~ cos(φ~q~ + δ~q~), so the logit is an additive model of bounded ridge functions; features on different qubits interact only through the interaction layer. The identity was also verified numerically against the simulator.
- **Proposition 2 (balance bound).** Under IBIP, the total importance on any two qubits differs by at most I~1~ − I~D~; under importance-blocking the gap can reach K(I~1~ − I~D~).
- **Proposition 3 (uninformative qubit).** A qubit fed only label-independent features cannot lower the Bayes risk, and its population gradient vanishes at W~q~ = 0.

Together these state when balancing should help (relative to allocations that concentrate signal) and when it should not (relative to an allocation whose blocks are already informative and coherent). We tested the predictions (Section 3.2, p. 10): on WDBC every block of features is highly informative under every allocation (weakest-block mean AUC 0.946 even under sequential allocation), so the starvation case does not arise, consistent with the small allocation effects. We also report what the theory did not predict: the weakest-block AUC does not order the strategies.

### Comment 3
> *Feature ranking: out-of-fold or validation-based importance; stability across seeds; top-k frequency; alternative importance measures; deterministic execution.*

**Response.** All five suggestions were implemented (Sections 2.2, p. 4, and 3.3, pp. 11–12; Table 5), and we went further by adding two measures designed for correlated features.

1. **Out-of-fold importance.** Within each training partition, XGBoost is fitted on four inner folds and each feature is permuted 20 times in the held-out inner fold; importances are averaged over five inner folds. The test partition is never used. This ranking feeds every IBIP and importance-blocked model.
2. **Stability.** Across the 20 training splits, the mean pairwise Spearman correlation of the rank vectors was 0.367 (top-10 Jaccard 0.477). With the training split fixed and only the random state varied, the values were similar (ρ = 0.336), so the instability comes mainly from the estimator, which spreads importance unpredictably among WDBC's near-collinear features.
3. **Top-10 frequency.** We computed, for seven measures, how often each feature appeared in the top 10 across the 20 splits (Section 3.3). Under XGBoost the stable core was worst concave points (100%), worst texture (100%), worst area (95%), mean texture (90%), worst radius (85%).
4. **Alternative and correlation-aware measures.** IBIP was rerun with eight measures (Table 5). Two of them are new and address correlated features: a **grouped** out-of-fold permutation importance, which clusters features with |ρ| ≥ 0.8 and permutes each cluster jointly, and a **conditional** out-of-fold permutation importance, which permutes each feature only within strata of its correlated partners. The grouped ranking was far more stable than the XGBoost ranking (ρ = 0.845 vs. 0.367); the conditional ranking was the least stable (ρ = 0.183), because little importance remains once correlated partners are conditioned on. Across all eight measures, five-seed IBIP accuracy ranged from 95.26% to 97.02%. Over 20 seeds and 5 × 5 cross-validation, neither correlation-aware ranking made IBIP more accurate (20 seeds: 96.67% and 96.67%, vs. 97.19% with the default ranking).
5. **Deterministic execution.** XGBoost and the permutations run single-threaded with fixed seeds and a stable sort; repeating a ranking on the same data gives bit-identical output, and the in-sample and grouped rankings were reproduced exactly on a second machine. All rankings are cached with a hash of the training data, so any fit can be regenerated.

### Comment 4
> *A stronger statistical framework is needed... paired out-of-fold predictions or an appropriate repeated-resampling procedure.*

**Response.** We now use both approaches the Reviewer suggested (Section 2.10, p. 9; Section 3.1, pp. 9–10).

- **Repeated resampling.** Stratified 5-fold cross-validation repeated five times (25 folds). Because training sets overlap, fold-level differences are tested with the corrected resampled t-test of Nadeau and Bengio, with corrected 95% confidence intervals (Tables 3, 4 and 9).
- **Paired out-of-fold predictions.** Each repetition gives every one of the 569 patients one out-of-fold prediction per allocation; allocations are compared with McNemar's exact test and with the Wilcoxon test on per-sample Brier scores.
- **Hold-out replication and multiplicity.** All allocation comparisons and both topology suites now use 20 seeds, and comparisons among topologies use Holm-adjusted p-values. Five-seed analyses are kept only for the optimizer, hyperparameter and importance-measure comparisons, and are labelled as exploratory.

### Comment 5
> *Since the proposed method achieves mean accuracy below SVM and XGBoost, the practical advantage of the quantum-inspired approach over classical methods is unclear.*

**Response.** We agree that there is no practical diagnostic or computational advantage, and the manuscript now says so directly.

- The motivation is stated as methodological (Introduction, p. 2; Section 4.3, p. 17): the quantum-inspired classifier reproduces the parameterization, gates, Pauli-Z readout and parameter-shift training of a shallow hardware VQC while being exactly simulable and deterministic, so design choices such as allocation can be studied with paired statistics, free of shot noise and device error.
- **Accuracy (Table 7, p. 14).** Over 20 seeds, logistic regression (97.98%), IBIP with uncoupled qubits (97.81%), the linear SVM (97.72%), the RBF-SVM (97.46%) and sequential CNOT-Star (97.41%) lie within about half a point of one another, and all are more accurate than XGBoost (96.80%).
- The Abstract, Introduction and Conclusions now state explicitly that the study is investigative, intended to examine a new allocation methodology and a family of interaction topologies rather than to propose a diagnostic tool, and that further research on additional datasets, deeper circuits and hardware is welcome.
- **Cost (Table 8, p. 15).** Training is three to four orders of magnitude slower (about 34 s vs. milliseconds). We state that the model offers no accuracy or cost advantage.

### Comment 6
> *Parkinson's disease dataset: ... A subject-independent evaluation is necessary.*

**Response.** Corrected (Section 2.9, p. 8; Section 3.7, pp. 15–16; Table 9; Figure 6).

- Subject identifiers were extracted from the recording names (32 identifiers: 24 patients, 8 controls, 6–7 recordings each; we note that the dataset description lists 31 individuals).
- All Parkinson's results use stratified group 5-fold cross-validation, repeated five times, with the subject as the group; no subject appears in both training and test folds (verified for every fold).
- Removing the leakage made the task considerably harder: QIVC accuracy fell to 72.8–77.9%, no model exceeded 53% specificity, and the RBF-SVM's higher accuracy (82.9%) came largely from predicting the majority class (ROC-AUC 0.683). No allocation difference was significant with either the CNOT-Star or the uncoupled circuit, and we state that this dataset cannot discriminate between allocations. The earlier Parkinson's conclusion has been withdrawn.

### Comment 7
> *Cleveland heart disease dataset: the six missing values were imputed using medians calculated on the complete dataset before splitting.*

**Response.** Corrected (Section 2.9, p. 8; Section 3.7, pp. 15–16; Table 9).

- The data file keeps the six values missing (four in the vessel count, two in thalassemia), and median imputation is fitted on each training partition only, in the same step as standardization and ranking.
- With 5 × 5 cross-validation and CNOT-Star, IBIP was 4.43 points more accurate than importance-blocking (corrected p = 0.232) and within one point of sequential and random allocation. With the uncoupled circuit, importance-blocking was not less accurate, so the concentration penalty on this dataset is specific to CNOT-Star; the manuscript says so. Logistic regression and the RBF-SVM remained the most accurate models.

### Comment 8
> *Robustness to optimizer and hyperparameters: compare with Adam and SGD; validate gradients; convergence curves; learning rate and interference strength; initialization and variability.*

**Response.** All five points were addressed (Section 2.7, p. 7; Section 3.5, pp. 13–14; Table 2; Figure 5).

1. **Gradient validation.** Against central finite differences (ε = 10⁻⁶; ten training samples; three architectures; at initialization and after five epochs), the exact parameter-shift gradients agreed to 2.3 × 10⁻¹⁰. The check exposed a weakness in the previous version, which applied the shift to the sigmoid output (errors up to 0.36, cosine similarity as low as 0.71). All results now use the exact gradients; the old rule is kept only for comparison.
2. **Optimizers.** SGD and Adam reached accuracies within 0.53 points of SuperGD for both allocations, and the ordering of the allocations was the same with every optimizer (Section 3.5).
3. **Convergence curves.** Figure 5a shows training-loss curves (mean ± SD over five seeds): Adam converges fastest; SuperGD and SGD follow almost identical curves.
4. **Learning rate and interference strength.** Figures 5b and 5c show a 5 × 5 grid (η ∈ {0.001, 0.003, 0.01, 0.03, 0.1}, λ ∈ {0, 0.25, 0.5, 0.75, 1}; five seeds per cell) for **both** allocations. Accuracy forms a plateau for 0.003 ≤ η ≤ 0.03 and λ ≤ 0.75 (97.02–97.72% sequential, 95.61–96.67% IBIP) that includes the default, and the ordering of the allocations is the same at every plateau point. Outside the plateau IBIP degraded less than sequential allocation (13 of 13 settings). λ = 1 degrades training because 1 + λ sin(πp) vanishes at p = −1/2 (mod 2), and the interference term gives no benefit over plain SGD.
5. **Initialization.** The initialization distributions are given in Section 2.4 and Table 2. With the split fixed and ten initializations, the accuracy SD was 0.65 (SuperGD), 0.50 (SGD) and 1.31 (Adam) points, smaller than the variation across data splits.

### Comment 9
> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the available evidence is insufficient to support a broad conclusion about the role of entanglement.*

**Response.** We agree, narrowed the claim and strengthened the evidence (Section 3.4, pp. 12–13; Table 6; Figure 4; Section 4.2, p. 17).

- Both topology suites now use **20 seeds** (previously 5), with Holm-adjusted p-values across topologies.
- Under sequential allocation no CNOT topology differed from the uncoupled circuit; under IBIP every CNOT topology was less accurate, by 0.6–1.3 points (significant after Holm adjustment for CNOT-Chain and Full-Mesh). The cyclic CNOT-Ring reduced accuracy by 7.8 and 9.8 points. We report this allocation–topology interaction without a causal claim.
- The external datasets were also evaluated with the uncoupled circuit, and their conclusions did not depend on the topology except for the concentration penalty noted under Comment 7.
- The manuscript restricts the conclusion to single-layer circuits on two and three qubits and states that deeper circuits, more qubits, strongly interacting features or hardware noise could behave differently. The earlier entanglement-entropy paragraph was removed.

### Comment 10
> *The paper does not report training time, parameter counts, or computational complexity for the different architectures.*

**Response.** Added (Table 8 and Section 3.6, pp. 14–15; Section 4.3, p. 17).

- Table 8 reports, for every model, the trainable parameters or stored values, training time on one CPU thread, per-sample inference latency and per-epoch training complexity.
- The quantum-inspired models have 37–40 parameters, against 31 for logistic regression, 3,008 stored values for the RBF-SVM and 2,880 tree nodes for the Random Forest; training takes about 14 s (two qubits) and 34 s (three qubits), against milliseconds for the classical models.
- Each training sample needs 1 + 6n circuit evaluations of cost O(n·2^n^), giving O(N·(D + n²·2^n^)) per epoch; Section 4.3 discusses memory scaling and the number of shots needed on hardware.

---

**Other changes.** The four-way allocation ablation uses 20 seeds and 5 × 5 cross-validation and was repeated with the uncoupled circuit; the limitations section was rewritten after the additional analyses above removed several earlier limitations; the two-qubit, optimizer and threshold results are reported in the text (Sections 3.4, 3.5 and 3.6) so that the manuscript stays within 20 pages; there is no Supplementary Material; seven references were added (refs. 27–33). The repository contains the pipeline, the analysis script, the cached rankings, every stored fit with its test-set predictions, and an independent script that recomputes the headline statistics from the raw fits.

We thank the Reviewer again. These comments made the study considerably more rigorous, even though the corrected analysis weakened the advantage originally attributed to IBIP.

Sincerely,  
Daksh Kaila, on behalf of all authors
