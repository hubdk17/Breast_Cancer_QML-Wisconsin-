# Response to the Reviewer (Second Revision)

**Journal:** Academia Quantum  
**Manuscript:** Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis  
**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri

Dear Reviewer,

Thank you for this second careful review. Your comments were specific enough to act on directly, and they led us to rebuild the experimental pipeline rather than add analyses on top of the old one. Below we answer each comment and point to the place in the revised manuscript where the change appears. Page numbers refer to the clean revised manuscript. Changes are highlighted in yellow in the marked copy.

**A change that affects several answers.** To address Comments 3, 4 and 8 together, we regenerated every number in the manuscript with one deterministic pipeline. That pipeline has three parts. The feature ranking is now computed out of fold within each training partition and runs single-threaded. The gradients are now exact parameter-shift gradients on the expectation values. Every split is now resampled in the same way. In total the pipeline produced 821 model fits, plus the classical baselines; every table and figure is computed from these stored fits by a single script (Section 2.10, p. 8). As a reproducibility check, 192 fits were run independently on two different machines and operating systems. All accuracies were identical, and predicted probabilities differed by at most 2.3 × 10⁻¹⁴.

One consequence matters for Comment 1. Under the corrected pipeline, the 20-seed difference between IBIP and sequential allocation on WDBC is **no longer significant** (−0.22 points, 95% CI [−1.08, +0.64], p = 0.601; previously −1.05 points, p = 0.013). Sequential allocation is still numerically ahead in every resampling scheme and gives better-calibrated probabilities. We report this change openly and do not use it to argue that IBIP is better.

---

### Comment 1
> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method... The authors should avoid presenting IBIP as a universally preferable strategy.*

**Response.** We agree, and the revised manuscript no longer presents IBIP as a preferable strategy. The contribution is now stated in three parts.

1. A formal account of how allocation enters this model class (Section 2.6, p. 6).
2. Controlled evidence that interleaving protects against concentrating the top-ranked features on one qubit.
3. Evidence that interleaving does **not** outperform an allocation that follows a natural feature grouping.

The Abstract, Introduction (p. 2), Section 4.1 (p. 16) and Conclusions (p. 18) say so explicitly.

The WDBC results now read as follows (Table 3, p. 9; Table 4, p. 9; Figure 3, p. 10).

- **IBIP vs. sequential.** There is no significant difference in any scheme.
  - 5 seeds: −1.58 points, p = 0.137.
  - 20 seeds: −0.22 points, p = 0.601.
  - 5 × 5 cross-validation: −0.71 points, corrected p = 0.423.
  - Sample-level McNemar tests: p = 0.18–0.80.
  - Sequential allocation had a lower Brier score in all five repetitions (Wilcoxon p ≤ 0.039).
- **IBIP vs. importance-blocked.** IBIP was more accurate.
  - 20 seeds: +1.36 points, p = 0.010.
  - Cross-validation: +1.79 points, corrected p = 0.094.
  - IBIP made fewer errors in all five out-of-fold repetitions; McNemar p < 0.05 in 3 of 5.

We also say plainly why the 20-seed result changed (p. 9). The previous analysis used an in-sample, multithreaded ranking and approximate gradients. The robust conclusion is that IBIP does not beat the domain grouping on WDBC.

### Comment 2
> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*

**Response.** We added Section 2.6, "Theoretical Analysis of Feature Allocation" (p. 6). It contains three propositions, each with a proof or proof sketch.

- **Proposition 1 (single-projection bottleneck).** Each qubit receives its features only through one scalar projection. For uncoupled qubits, the output is z~q~ = A~q~ cos(φ~q~ + δ~q~), so the logit is an additive model of bounded ridge functions. Features on different qubits can interact only through the interaction layer. We also verified this identity numerically against the simulator.
- **Proposition 2 (balance bound).** Under IBIP, the total importance on any two qubits differs by at most I~1~ − I~D~. Under importance-blocking, the gap can reach K(I~1~ − I~D~).
- **Proposition 3 (uninformative qubit).** A qubit that is fed only label-independent features cannot lower the Bayes risk. Its population gradient also vanishes at W~q~ = 0.

Together, these results state when balancing should help. It should help relative to allocations that concentrate signal and could starve a qubit. It should not help relative to an allocation whose blocks are already informative and coherent.

We tested these predictions empirically (Section 3.2, p. 10). On WDBC, every block of features is highly informative under every allocation: the weakest block has a mean AUC of 0.946 even under sequential allocation. The starvation case therefore does not arise, which is consistent with the small allocation effects we observe. The data also showed something the theory alone did not predict: the AUC of the weakest block does not order the strategies. We report this.

### Comment 3
> *Feature ranking: out-of-fold or validation-based importance; stability across seeds; top-k frequency; alternative importance measures; deterministic execution.*

**Response.** We implemented all five suggestions (Sections 2.2, p. 4, and 3.3, pp. 10–11; Table 5; Figure 4).

1. **Out-of-fold importance.** Within each training partition, XGBoost is fitted on four inner folds and features are permuted (20 repeats) in the held-out inner fold, averaged over five inner folds. The test partition is never used. This ranking now feeds every IBIP and importance-blocked model in the paper.
2. **Stability across splits and seeds.** Across the 20 training splits, the mean pairwise Spearman correlation of the rank vectors was ρ = 0.367 and the mean top-10 Jaccard overlap was 0.477. We then fixed the training split and varied only the random state; this gave similar values (ρ = 0.336, Jaccard = 0.408). The instability therefore comes mainly from the estimator, which spreads importance unpredictably among WDBC's near-collinear features, rather than from the data split.
3. **Top-10 frequency.** Figure 4 reports, for five measures, how often each feature appeared in the top 10. Under XGBoost the stable core was worst concave points (100%), worst texture (100%), worst area (95%), mean texture (90%), worst radius (85%).
4. **Alternative measures.** IBIP was rerun with six importance measures. Five-seed accuracy ranged from 95.26% to 96.84%, with ROC-AUC ≥ 0.986 (Table 5). The most stable rankings (mutual information and ANOVA F, ρ ≥ 0.98) were not the most accurate.
5. **Deterministic execution.** XGBoost and the permutations run single-threaded with fixed seeds, and ties are broken with a stable sort. Repeating a ranking on the same data gives bit-identical output. All non-XGBoost rankings (96 in total) were reproduced exactly on a second machine. All rankings are cached together with a hash of the training data, so any fit can be regenerated.

### Comment 4
> *A stronger statistical framework is needed... paired out-of-fold predictions or an appropriate repeated-resampling procedure.*

**Response.** We now use both approaches the Reviewer suggested (Section 2.10, p. 8; Section 3.1, p. 9).

- **Repeated resampling.** We ran stratified 5-fold cross-validation repeated five times (25 folds). Because training sets overlap across folds, the folds are not independent. We therefore test fold-level differences with the corrected resampled t-test of Nadeau and Bengio and report the corrected 95% CIs (Tables 3, 4 and 12).
- **Paired out-of-fold predictions.** Each repetition gives every one of the 569 patients a single out-of-fold prediction from each allocation. We compare allocations with McNemar's exact test on the discordant patients and with the Wilcoxon test on per-sample Brier scores.
- **Hold-out replication.** The allocation comparison was replicated over 20 seeds for all four allocations, not only IBIP and sequential.

Five-seed results are kept only for the topology and optimizer analyses, and they are labelled as exploratory.

### Comment 5
> *Since the proposed method achieves mean accuracy below SVM and XGBoost, the practical advantage of the quantum-inspired approach over classical methods is unclear.*

**Response.** We agree that there is no practical diagnostic or computational advantage, and the manuscript now says so directly.

- The motivation is now stated as methodological (Introduction, p. 2; Section 4.3, p. 17). The quantum-inspired classifier reproduces the parameterization, gates, Pauli-Z readout and parameter-shift training of a shallow hardware VQC while being exactly simulable and deterministic. This lets design choices such as allocation be studied with paired statistics, free of shot noise and device error.
- **Accuracy (Table 9, p. 14).** Sequential CNOT-Star reached 97.37%. This is above XGBoost (96.84%) and within 0.4 points of logistic regression (97.54%) and the RBF-SVM (97.72%).
- **Cost (Table 10, p. 14).** The new cost table shows training is three to four orders of magnitude slower: about 34 s, against milliseconds for the classical models. We state that the model offers no accuracy or cost advantage.

### Comment 6
> *Parkinson's disease dataset: ... A subject-independent evaluation is necessary.*

**Response.** We agree and have corrected this (Section 2.9, p. 8; Section 3.9, p. 15; Table 12; Figure 7).

- Subject identifiers were extracted from the recording names: 32 subjects, of whom 24 are patients and 8 controls, with 6–7 recordings each.
- All Parkinson's results now use stratified group 5-fold cross-validation, repeated five times, with the subject as the group. No subject appears in both training and test folds, and we verified this for every fold.

Removing the leakage made the task considerably harder.

- QIVC accuracy fell to 72.8–77.9%, and specificity was 40–50% for all models.
- The RBF-SVM reached 82.9% accuracy largely by predicting the majority class (ROC-AUC 0.683).
- No allocation difference was significant (IBIP − sequential −3.65 points, corrected p = 0.467).

We now state that this dataset cannot discriminate between allocations. The earlier Parkinson's conclusion has been withdrawn.

### Comment 7
> *Cleveland heart disease dataset: the six missing values were imputed using medians calculated on the complete dataset before splitting.*

**Response.** Corrected (Section 2.9, p. 8; Section 3.9, p. 15; Table 12).

- The data file now keeps the six values missing (four in the vessel count, two in thalassemia).
- Median imputation is fitted on each training partition only and then applied to the test partition, in the same pipeline step as standardization and ranking.
- The heart-disease results come from 5 × 5 cross-validation:
  - IBIP was 4.43 points more accurate than importance-blocking (corrected p = 0.232).
  - IBIP was within one point of sequential and random allocation.
  - Logistic regression and the RBF-SVM remained the most accurate models.

### Comment 8
> *Robustness to optimizer and hyperparameters: compare with Adam and SGD; validate gradients; convergence curves; learning rate and interference strength; initialization and variability.*

**Response.** We addressed all five points (Section 2.7, p. 7; Section 3.6, p. 13; Table 2; Table 8; Figure 6).

1. **Gradient validation.** We compared the gradients with central finite differences (ε = 10⁻⁶). The comparison used ten training samples and three architectures, both at initialization and after five epochs.
   - The exact parameter-shift gradients agreed to a maximum error of 2.3 × 10⁻¹⁰.
   - The check exposed a weakness in the previous version: it applied the shift to the sigmoid output, which is only an approximation (errors up to 0.36, cosine similarity as low as 0.71).
   - All results in this revision therefore use the exact gradients. We describe the change transparently and keep the old rule only as a comparison.
2. **Optimizers.** SGD and Adam reached accuracies within 0.53 points of SuperGD for both allocations, and sequential allocation stayed ahead of IBIP with every optimizer (Table 8). The previous update rule reached similar accuracy but converged more slowly.
3. **Convergence curves.** Figure 6a shows training-loss curves (mean ± SD over five seeds) for all four optimizers. Adam converges fastest, while SuperGD and SGD follow almost identical curves.
4. **Learning rate and interference strength.** Figure 6b shows a 5 × 5 grid over η ∈ {0.001, 0.003, 0.01, 0.03, 0.1} and λ ∈ {0, 0.25, 0.5, 0.75, 1}, with five seeds per cell.
   - Accuracy forms a plateau (97.02–97.72%) for 0.003 ≤ η ≤ 0.03 and λ ≤ 0.75, which includes the default setting.
   - λ = 1 degrades training. With λ = 1 the factor 1 + λ sin(πp) vanishes at p = −1/2 (mod 2), so parameters can stall.
   - We state plainly that the interference term gives no benefit over plain SGD here.
5. **Initialization and variability.** The initialization distributions are now given in Section 2.4 and Table 2. With the split fixed and ten initializations, the accuracy SD was 0.65 (SuperGD), 0.50 (SGD) and 1.31 (Adam) points. This is smaller than the variation across data splits.

### Comment 9
> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the available evidence is insufficient to support a broad conclusion about the role of entanglement.*

**Response.** We agree and have narrowed the claim (Section 3.5, p. 12; Section 4.2, p. 17; Conclusions).

- The manuscript now states only that, in single-layer circuits on two and three qubits, trained on WDBC with five seeds, entangling topologies did not differ significantly from independent qubits. Paired differences ranged from −0.53 to +0.70 points, and the cyclic CNOT-Ring was the only clear effect (−7.9 and −9.3 points).
- We say explicitly that this does not support a general statement about entanglement in variational classifiers, and that deeper circuits, more qubits, strongly interacting features or hardware noise could behave differently.
- Proposition 1 gives a plausible reason for the null result: uncoupled qubits already form an additive model that can approximate WDBC's near-linear boundary.
- We removed the earlier descriptive entanglement-entropy paragraph, because it could be read as a causal argument.

### Comment 10
> *The paper does not report training time, parameter counts, or computational complexity for the different architectures.*

**Response.** Added (Table 10 and Section 3.7, p. 14; Section 4.4, p. 17).

- For every model, Table 10 now reports:
  - the number of trainable parameters or stored values;
  - training time on a single CPU thread;
  - per-sample inference latency;
  - per-epoch training complexity.
- The quantum-inspired models have 37–40 parameters, against 31 for logistic regression, 3,008 stored values for the RBF-SVM and 2,880 tree nodes for the Random Forest.
- Training takes about 14 s (two qubits) and 34 s (three qubits), against milliseconds for the classical models.
- The per-epoch cost is O(N·(D + P·n·2^n^)), where P = 2D + 3n + 1 circuit evaluations are needed for the parameter-shift gradients.
- Section 4.4 discusses memory scaling and the number of shots needed on hardware.

---

**Other changes.**

- The four-way allocation ablation now uses 20 seeds and 5 × 5 cross-validation.
- Two-qubit results are reported alongside the three-qubit results (Table 6; Figure 5).
- The confusion matrices and the threshold analysis are merged into one table (Table 11).
- Seven references were added (refs. 27–33).
- The manuscript remains within 20 pages.
- The code repository contains the pipeline (experiments/r2_pipeline.py), the analysis (experiments/r2_analyze.py), the cached rankings, every stored fit with its test-set predictions, and an independent script that recomputes the headline statistics from the raw fits.

We thank the Reviewer again. These comments made the study considerably more rigorous, even though the corrected analysis weakened the advantage originally attributed to IBIP.

Sincerely,
Daksh Kaila, on behalf of all authors
