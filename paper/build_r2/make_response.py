# -*- coding: utf-8 -*-
import sys, json
sys.path.insert(0, '/home/claude/build/r2')
import content_r2 as C
S, X = C.S, C.X
T3, T4, T10, T11, T12, T5, T6 = C.T3, C.T4, C.T10, C.T11, C.T12, C.T5, C.T6
a20, acv, ct = C.a20, C.acv, C.ACV['corrected_t']
A5 = C.A5['accuracy']
blk20, blkcv, rnd20 = C.blk20, C.blkcv, C.rnd20
OOF = C.OOF
sg, pv = C.sg, C.pv
def pvp(p): return pv(p).replace('*', '')
park, heart = T12['parkinsons'], T12['heart_disease']
opt = T11['optimizers']; O = lambda a, l: opt[f"{a}|{l}"]
init = T11['init']; sw = T11['sweep']
plateau = [v['acc'] for k, v in sw.items() if 0.003 <= float(k.split('|')[0]) <= 0.03 and float(k.split('|')[1]) <= 0.75]
ms = X['model_sizes']
gx = X['gradient_check']['configs']
gmax = max(gx[c][s]['exact']['max_abs_error'] for c in gx for s in gx[c] if s != 'n_params')
gapp = max(gx[c][s]['approx']['max_abs_error'] for c in gx for s in gx[c] if s != 'n_params')
gcos = min(gx[c][s]['approx']['min_cosine'] for c in gx for s in gx[c] if s != 'n_params')
xg = T10['xgboost']; xfix = T10['xgboost_fixed_split_rng']
CC = json.load(open('/home/claude/breast_cancer_qml-wisconsin-/results/r2/crosscheck.json'))
mcp = [OOF[r]['mcnemar_ibip_vs_sequential']['p'] for r in OOF]
mcb = [OOF[r]['mcnemar_ibip_vs_importance_blocked']['p'] for r in OOF]
bw = max(OOF[r]['brier_wilcoxon_ibip_vs_sequential'] for r in OOF)
ring = T6['cnot_ring']
vs_i = [T6[t][a]['vs_none'] for t in T6 if t not in ('none', 'cnot_ring') for a in ('ibip', 'sequential')]
rk = [("xgboost", "XGBoost OOF permutation (default)"), ("xgboost_in_sample", "XGBoost in-sample permutation"), ("random_forest", "Random Forest permutation"), ("mutual_info", "Mutual information"), ("anova_f", "ANOVA F"), ("rfe", "RFE")]

def top4():
    fr, mr = xg['top10_freq'], xg['mean_rank']
    fs = sorted(fr, key=lambda f: (-fr[f], mr[f]))[:5]
    return ", ".join(f"{f} ({fr[f]*100:.0f}%)" for f in fs)

T4I = S['table4_independent']; E10 = S['e10']
i_seq, i_blk, i_rnd = T4I['sequential']['vs_ibip_20'], T4I['importance_blocked']['vs_ibip_20'], T4I['random']['vs_ibip_20']
cnot3 = ['cnot_star', 'cnot_chain', 'full_mesh']
cnot_drop = [abs(T6[t]['ibip']['vs_none']['diff']) for t in cnot3]
cnot_sig = [t for t in cnot3 if T6[t]['ibip']['vs_none']['p_holm'] < 0.05]
NAMES = {'cnot_star': 'CNOT-Star', 'cnot_chain': 'CNOT-Chain', 'full_mesh': 'Full-Mesh'}
swi = T11['sweep_ibip']; sws = T11['sweep']
plat = lambda k: 0.003 <= float(k.split('|')[0]) <= 0.03 and float(k.split('|')[1]) <= 0.75
pl_i = [swi[k]['acc'] for k in swi if plat(k)]
off_better = sum(1 for k in swi if not plat(k) and swi[k]['acc'] > sws[k]['acc']); off_n = sum(1 for k in swi if not plat(k))
hd = T12['heart_disease']; pdd = T12['parkinsons']
md = f"""# Response to the Reviewer (Second Revision)

**Journal:** Academia Quantum  
**Manuscript:** Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis  
**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri

Dear Reviewer,

Thank you for this second careful review. Your comments led us to rebuild the experimental pipeline rather than add analyses on top of the old one. Below we answer each comment and point to where the change appears; page numbers refer to the clean revised manuscript. In the marked copy, sections that were rewritten substantially carry the note "[This section has been edited substantially.]" under their headings, and smaller changes elsewhere are highlighted in yellow.

**A change that affects several answers.** To address Comments 3, 4 and 8 together, every number in the manuscript was regenerated with one deterministic pipeline: the feature ranking is computed out of fold within each training partition and runs single-threaded, the gradients are exact parameter-shift gradients on the expectation values, and every comparison uses matched splits. The pipeline produced {S['n_runs']} model fits plus the classical baselines, and every table and figure is computed from the stored fits by a single script (Section 2.10, p. 9). As a reproducibility check, {CC['n_pairs']} fits were run independently on two machines with different operating systems. For all {CC['n_stable_lr']} fits with learning rates up to 0.03, which include every configuration of the main analyses, accuracies were identical and predicted probabilities differed by at most {C.sci(CC['max_diff_stable'])}. Only at the unstable learning rate η = 0.1 did rounding differences grow during training ({CC['n_lr01_diverged']} of {CC['n_lr01']} fits); the manuscript states this.

One consequence matters for Comment 1. Under the corrected pipeline, the 20-seed difference between IBIP and sequential allocation with the primary CNOT-Star circuit is **no longer significant** ({sg(a20['diff'])} points, 95% CI [{sg(a20['ci_lo'])}, {sg(a20['ci_hi'])}], {pvp(a20['p_t'])}; previously −1.05 points, p = 0.013). We report this openly and do not use it to argue that IBIP is better.

---

### Comment 1
> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method... The authors should avoid presenting IBIP as a universally preferable strategy.*

**Response.** We agree, and the revised manuscript no longer presents IBIP as a preferable strategy. The contribution is now stated as (i) a formal account of how allocation enters this model class (Section 2.6, pp. 6–7); (ii) controlled evidence that interleaving protects against concentrating the top-ranked features on one qubit; and (iii) evidence that interleaving does **not** outperform an allocation that follows a natural feature grouping. The Abstract, Introduction (p. 2), Section 4.1 (p. 16) and Conclusions (p. 18) say so explicitly.

The WDBC results now read as follows (Tables 3 and 4, p. 10; Figure 3, p. 10).

- **IBIP vs. sequential (CNOT-Star).** No significant difference in any scheme: 5 seeds {sg(A5['diff'])} points ({pvp(A5['p_t'])}); 20 seeds {sg(a20['diff'])} ({pvp(a20['p_t'])}); 5 × 5 cross-validation {sg(acv['diff'])} (corrected {pvp(ct['p'])}); sample-level McNemar p = {min(mcp):.2f}–{max(mcp):.2f}. Sequential allocation had a lower Brier score in all five repetitions (Wilcoxon p ≤ {bw:.3f}).
- **IBIP vs. importance-blocked (CNOT-Star).** IBIP was more accurate: {sg(blk20['diff'])} points over 20 seeds ({pvp(blk20['p_t'])}); {sg(blkcv['diff'])} in cross-validation (corrected {pvp(blkcv['p'])}); fewer errors in all five out-of-fold repetitions.
- **Dependence on the circuit (new).** With uncoupled qubits, IBIP was nominally the most accurate allocation over 20 seeds ({T4I['ibip']['acc20']:.2f}%; {sg(i_seq['diff'])} vs. sequential, {pvp(i_seq['p_t'])} unadjusted), but this margin would not survive multiplicity correction and is described as indicative only (Section 3.2, p. 10). The manuscript therefore concludes that neither allocation is uniformly better.

### Comment 2
> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*

**Response.** We added Section 2.6, "Theoretical Analysis of Feature Allocation" (pp. 6–7), with three propositions and their proofs or proof sketches.

- **Proposition 1 (single-projection bottleneck).** Each qubit receives its features only through one scalar projection. For uncoupled qubits, z~q~ = A~q~ cos(φ~q~ + δ~q~), so the logit is an additive model of bounded ridge functions; features on different qubits interact only through the interaction layer. The identity was also verified numerically against the simulator.
- **Proposition 2 (balance bound).** Under IBIP, the total importance on any two qubits differs by at most I~1~ − I~D~; under importance-blocking the gap can reach K(I~1~ − I~D~).
- **Proposition 3 (uninformative qubit).** A qubit fed only label-independent features cannot lower the Bayes risk, and its population gradient vanishes at W~q~ = 0.

Together these state when balancing should help (relative to allocations that concentrate signal) and when it should not (relative to an allocation whose blocks are already informative and coherent). We tested the predictions (Section 3.2, p. 10): on WDBC every block of features is highly informative under every allocation (weakest-block mean AUC {C.BS['sequential']['min']:.3f} even under sequential allocation), so the starvation case does not arise, consistent with the small allocation effects. We also report what the theory did not predict: the weakest-block AUC does not order the strategies.

### Comment 3
> *Feature ranking: out-of-fold or validation-based importance; stability across seeds; top-k frequency; alternative importance measures; deterministic execution.*

**Response.** All five suggestions were implemented (Sections 2.2, p. 4, and 3.3, pp. 11–12; Table 5), and we went further by adding two measures designed for correlated features.

1. **Out-of-fold importance.** Within each training partition, XGBoost is fitted on four inner folds and each feature is permuted 20 times in the held-out inner fold; importances are averaged over five inner folds. The test partition is never used. This ranking feeds every IBIP and importance-blocked model.
2. **Stability.** Across the 20 training splits, the mean pairwise Spearman correlation of the rank vectors was {xg['rho']:.3f} (top-10 Jaccard {xg['jacc10']:.3f}). With the training split fixed and only the random state varied, the values were similar (ρ = {xfix['rho']:.3f}), so the instability comes mainly from the estimator, which spreads importance unpredictably among WDBC's near-collinear features.
3. **Top-10 frequency.** We computed, for seven measures, how often each feature appeared in the top 10 across the 20 splits (Section 3.3). Under XGBoost the stable core was {top4()}.
4. **Alternative and correlation-aware measures.** IBIP was rerun with eight measures (Table 5). Two of them are new and address correlated features: a **grouped** out-of-fold permutation importance, which clusters features with |ρ| ≥ 0.8 and permutes each cluster jointly, and a **conditional** out-of-fold permutation importance, which permutes each feature only within strata of its correlated partners. The grouped ranking was far more stable than the XGBoost ranking (ρ = {T10['grouped_rf']['rho']:.3f} vs. {xg['rho']:.3f}); the conditional ranking was the least stable (ρ = {T10['conditional_rf']['rho']:.3f}), because little importance remains once correlated partners are conditioned on. Across all eight measures, five-seed IBIP accuracy ranged from {min(T10[k]['ibip_acc5'] for k in T10 if 'ibip_acc5' in T10[k]):.2f}% to {max(T10[k]['ibip_acc5'] for k in T10 if 'ibip_acc5' in T10[k]):.2f}%. Over 20 seeds and 5 × 5 cross-validation, neither correlation-aware ranking made IBIP more accurate (20 seeds: {E10['grouped_ibip|20']['acc']:.2f}% and {E10['conditional_ibip|20']['acc']:.2f}%, vs. {a20['mean_a']:.2f}% with the default ranking).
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
- **Accuracy (Table 7, p. 14).** Over 20 seeds, logistic regression ({C.T7['Logistic Regression']['acc20']:.2f}%), IBIP with uncoupled qubits ({C.T7['QIVC 3-qubit Independent, IBIP']['acc20']:.2f}%), the linear SVM ({C.T7['SVM (Linear)']['acc20']:.2f}%), the RBF-SVM ({C.T7['SVM (RBF)']['acc20']:.2f}%) and sequential CNOT-Star ({C.T7['QIVC 3-qubit, sequential']['acc20']:.2f}%) lie within about half a point of one another, and all are more accurate than XGBoost ({C.T7['XGBoost']['acc20']:.2f}%).
- The Abstract, Introduction and Conclusions now state explicitly that the study is investigative, intended to examine a new allocation methodology and a family of interaction topologies rather than to propose a diagnostic tool, and that further research on additional datasets, deeper circuits and hardware is welcome.
- **Cost (Table 8, p. 15).** Training is three to four orders of magnitude slower (about {ms['QIVC 3-qubit']['one_epoch_seconds']*50:.0f} s vs. milliseconds). We state that the model offers no accuracy or cost advantage.

### Comment 6
> *Parkinson's disease dataset: ... A subject-independent evaluation is necessary.*

**Response.** Corrected (Section 2.9, p. 8; Section 3.7, pp. 15–16; Table 9; Figure 6).

- Subject identifiers were extracted from the recording names (32 identifiers: 24 patients, 8 controls, 6–7 recordings each; we note that the dataset description lists 31 individuals).
- All Parkinson's results use stratified group 5-fold cross-validation, repeated five times, with the subject as the group; no subject appears in both training and test folds (verified for every fold).
- Removing the leakage made the task considerably harder: QIVC accuracy fell to {min(pdd[a]['accuracy']['mean'] for a in ('ibip','sequential','random','importance_blocked')):.1f}–{max(pdd[a]['accuracy']['mean'] for a in ('ibip','sequential','random','importance_blocked')):.1f}%, no model exceeded 53% specificity, and the RBF-SVM's higher accuracy ({pdd['SVM (RBF)']['accuracy']['mean']:.1f}%) came largely from predicting the majority class (ROC-AUC {pdd['SVM (RBF)']['roc_auc']['mean']:.3f}). No allocation difference was significant with either the CNOT-Star or the uncoupled circuit, and we state that this dataset cannot discriminate between allocations. The earlier Parkinson's conclusion has been withdrawn.

### Comment 7
> *Cleveland heart disease dataset: the six missing values were imputed using medians calculated on the complete dataset before splitting.*

**Response.** Corrected (Section 2.9, p. 8; Section 3.7, pp. 15–16; Table 9).

- The data file keeps the six values missing (four in the vessel count, two in thalassemia), and median imputation is fitted on each training partition only, in the same step as standardization and ranking.
- With 5 × 5 cross-validation and CNOT-Star, IBIP was {hd['ibip_vs_importance_blocked']['diff']:.2f} points more accurate than importance-blocking (corrected {pvp(hd['ibip_vs_importance_blocked']['p'])}) and within one point of sequential and random allocation. With the uncoupled circuit, importance-blocking was not less accurate, so the concentration penalty on this dataset is specific to CNOT-Star; the manuscript says so. Logistic regression and the RBF-SVM remained the most accurate models.

### Comment 8
> *Robustness to optimizer and hyperparameters: compare with Adam and SGD; validate gradients; convergence curves; learning rate and interference strength; initialization and variability.*

**Response.** All five points were addressed (Section 2.7, p. 7; Section 3.5, pp. 13–14; Table 2; Figure 5).

1. **Gradient validation.** Against central finite differences (ε = 10⁻⁶; ten training samples; three architectures; at initialization and after five epochs), the exact parameter-shift gradients agreed to {C.sci(gmax)}. The check exposed a weakness in the previous version, which applied the shift to the sigmoid output (errors up to {gapp:.2f}, cosine similarity as low as {gcos:.2f}). All results now use the exact gradients; the old rule is kept only for comparison.
2. **Optimizers.** SGD and Adam reached accuracies within 0.53 points of SuperGD for both allocations, and the ordering of the allocations was the same with every optimizer (Section 3.5).
3. **Convergence curves.** Figure 5a shows training-loss curves (mean ± SD over five seeds): Adam converges fastest; SuperGD and SGD follow almost identical curves.
4. **Learning rate and interference strength.** Figures 5b and 5c show a 5 × 5 grid (η ∈ {{0.001, 0.003, 0.01, 0.03, 0.1}}, λ ∈ {{0, 0.25, 0.5, 0.75, 1}}; five seeds per cell) for **both** allocations. Accuracy forms a plateau for 0.003 ≤ η ≤ 0.03 and λ ≤ 0.75 ({min(plateau):.2f}–{max(plateau):.2f}% sequential, {min(pl_i):.2f}–{max(pl_i):.2f}% IBIP) that includes the default, and the ordering of the allocations is the same at every plateau point. Outside the plateau IBIP degraded less than sequential allocation ({off_better} of {off_n} settings). λ = 1 degrades training because 1 + λ sin(πp) vanishes at p = −1/2 (mod 2), and the interference term gives no benefit over plain SGD.
5. **Initialization.** The initialization distributions are given in Section 2.4 and Table 2. With the split fixed and ten initializations, the accuracy SD was {init['supergd']['sd']:.2f} (SuperGD), {init['sgd']['sd']:.2f} (SGD) and {init['adam']['sd']:.2f} (Adam) points, smaller than the variation across data splits.

### Comment 9
> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the available evidence is insufficient to support a broad conclusion about the role of entanglement.*

**Response.** We agree, narrowed the claim and strengthened the evidence (Section 3.4, pp. 12–13; Table 6; Figure 4; Section 4.2, p. 17).

- Both topology suites now use **20 seeds** (previously 5), with Holm-adjusted p-values across topologies.
- Under sequential allocation no CNOT topology differed from the uncoupled circuit; under IBIP every CNOT topology was less accurate, by {min(cnot_drop):.1f}–{max(cnot_drop):.1f} points (significant after Holm adjustment for {' and '.join(NAMES[t] for t in cnot_sig)}). The cyclic CNOT-Ring reduced accuracy by {abs(ring['ibip']['vs_none']['diff']):.1f} and {abs(ring['sequential']['vs_none']['diff']):.1f} points. We report this allocation–topology interaction without a causal claim.
- The external datasets were also evaluated with the uncoupled circuit, and their conclusions did not depend on the topology except for the concentration penalty noted under Comment 7.
- The manuscript restricts the conclusion to single-layer circuits on two and three qubits and states that deeper circuits, more qubits, strongly interacting features or hardware noise could behave differently. The earlier entanglement-entropy paragraph was removed.

### Comment 10
> *The paper does not report training time, parameter counts, or computational complexity for the different architectures.*

**Response.** Added (Table 8 and Section 3.6, pp. 14–15; Section 4.3, p. 17).

- Table 8 reports, for every model, the trainable parameters or stored values, training time on one CPU thread, per-sample inference latency and per-epoch training complexity.
- The quantum-inspired models have 37–40 parameters, against 31 for logistic regression, {ms['SVM (RBF)']['stored_values']:,} stored values for the RBF-SVM and {ms['Random Forest']['stored_values']:,} tree nodes for the Random Forest; training takes about {ms['QIVC 2-qubit']['one_epoch_seconds']*50:.0f} s (two qubits) and {ms['QIVC 3-qubit']['one_epoch_seconds']*50:.0f} s (three qubits), against milliseconds for the classical models.
- Each training sample needs 1 + 6n circuit evaluations of cost O(n·2^n^), giving O(N·(D + n²·2^n^)) per epoch; Section 4.3 discusses memory scaling and the number of shots needed on hardware.

---

**Other changes.** The four-way allocation ablation uses 20 seeds and 5 × 5 cross-validation and was repeated with the uncoupled circuit; the limitations section was rewritten after the additional analyses above removed several earlier limitations; the two-qubit, optimizer and threshold results are reported in the text (Sections 3.4, 3.5 and 3.6) so that the manuscript stays within 20 pages; there is no Supplementary Material; seven references were added (refs. 27–33). The repository contains the pipeline, the analysis script, the cached rankings, every stored fit with its test-set predictions, and an independent script that recomputes the headline statistics from the raw fits.

We thank the Reviewer again. These comments made the study considerably more rigorous, even though the corrected analysis weakened the advantage originally attributed to IBIP.

Sincerely,  
Daksh Kaila, on behalf of all authors
"""
open('/home/claude/build/r2/resp/response_R2.md', 'w').write(md)
print(len(md.split()))
