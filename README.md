# Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers

Reproducible code and results for the manuscript:

> **"Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis"**
> Daksh Kaila, Monika Aggarwal, Samya Muhuri. Second revision (R2) submitted to *Academia Quantum*.

- Manuscript (R2): `paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx` / `.pdf`
- Marked copy (changes vs. R1 in yellow): `paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx` / `.pdf`
- Response to the reviewer: `paper/response_to_reviewers_R2.docx` / `.pdf`
- Supplementary Material: `paper/IBIP_QVQC_WDBC_Supplementary_R2.docx` / `.pdf`

## Reproducing every number in the R2 manuscript

All R2 tables, statistics and figures come from **one pipeline with one configuration** (exact parameter-shift gradients; SuperGD η = 0.01, λ = 0.5, 50 epochs; out-of-fold, single-threaded XGBoost permutation ranking):

```bash
python experiments/r2_pipeline.py rankings     # needs xgboost; results/r2/rankings_cache.json (already committed)
python experiments/r2_pipeline.py classical    # classical baselines -> results/r2/classical.jsonl
python experiments/r2_pipeline.py runs -j 8    # 1746 model fits, resumable -> results/r2/runs.jsonl (committed)
python experiments/r2_extras.py                # gradient check vs finite differences, model sizes, timings
python experiments/r2_analyze.py               # -> results/r2/summary.json, results/r2/tables/, results/r2/figures/
python experiments/r2_verify_independent.py    # recomputes the headline statistics from runs.jsonl independently
```

On Windows, `run_r2.bat` runs the first three steps. The rankings are cached with a SHA-256 hash of the exact training data and settings, so the model fits can be re-run without XGBoost. `results/r2/runs.jsonl` stores every fit with its configuration, feature allocation, test-set predictions and training curves. As a check, 328 fits were run on a Windows and a Linux machine (`results/r2/crosscheck.json`, `runs_cloud_*.jsonl`): for all 303 fits with learning rate ≤ 0.03 the accuracies were identical and probabilities agreed to 1.9e-12; at the unstable learning rate 0.1, rounding differences grow during training, so those fits are reproducible only on the same platform.

Older result folders (`results/tables/`, `results/statistical_rigor/`, `results/ranking_rigor/`, `results/optimizer_ablation/`, `results/complexity/`) belong to earlier versions and are superseded by `results/r2/`. The R1 training rule is kept as `QuantumInspiredClassifier(..., legacy_r1=True, grad_mode="approx")`; with it, the R1 scripts reproduce the R1 sequential-allocation results exactly (R1 IBIP rows depended on a multithreaded, non-deterministic ranking and cannot be reproduced bit-for-bit).

## Key R2 results (WDBC, three-qubit CNOT-Star)

| Protocol | IBIP accuracy (%) | Sequential accuracy (%) | IBIP − Sequential |
| :--- | :---: | :---: | :--- |
| 5 seeds | 95.79 ± 2.27 | 97.37 ± 1.75 | -1.58, p = 0.137 |
| 20 seeds | 97.19 ± 1.62 | 97.41 ± 1.16 | -0.22 [-1.08, +0.64], p = 0.601 |
| 5 × 5-fold CV | 96.77 ± 1.51 | 97.47 ± 2.00 | -0.71, corrected p = 0.423 |

IBIP and sequential allocation are statistically indistinguishable on WDBC (sequential is numerically ahead and better calibrated). IBIP is more accurate than importance-blocked allocation (+1.36 points over 20 seeds, p = 0.010). Full results: `results/r2/tables/` and `results/r2/summary.json`.

---

## Overview

Quantum-inspired variational classifiers (QIVCs) compress many continuous features into a few simulated qubits. This repository studies two design choices under matched seeds, splits and paired statistics:

1. **Feature allocation:** which features feed which qubit. Four strategies are compared:
   - **Sequential:** original column order.
   - **Random:** random equal-sized groups.
   - **Importance-Blocked:** top-ranked features packed together on the first qubit.
   - **IBIP (Importance-Balanced Interleaved Projection):** ranked features dealt round-robin across qubits.
2. **Interaction topology:**
   - Two-qubit gates: SWAP, √SWAP, iSWAP, CNOT, Independent.
   - Three-qubit graphs: CNOT-Star, CNOT-Chain, CNOT-Ring, Full-Mesh, SWAP-Star, SWAP-Chain, Independent.

The model applies a classical non-linear projection φ_q = π·tanh(W_qᵀx_q/√d_q), then exact complex statevector simulation (encoding R_y(φ_q)R_z(e_q), the interaction layer, variational R_y(v_q)R_z(v_q)), Pauli-Z expectations and a linear–sigmoid readout. It is trained with BCE loss, exact parameter-shift gradients and Superpositional Gradient Descent (SGD and Adam are also available). The 3-qubit model has 40 trainable parameters. At this scale the model is classically computable; no quantum advantage is claimed.

---

## Directory structure

```
data/                     WDBC, Parkinson's, Cleveland heart disease, Coimbra (+ download scripts)
src/
  dataset.py              preprocessing, stratified splits and folds (scaler fitted on training data only)
  ranking.py              feature rankers and the four allocation strategies
  quantum_circuit.py      gate matrices and statevector utilities
  models.py               QIVC: projection, statevector simulation, shift-based gradients, SuperGD
  optimizers.py           SuperGD, SGD, Adam
  classical_baselines.py  SVM (RBF/linear), logistic regression, XGBoost, random forest, ridge
  evaluation.py           paired t-test, Wilcoxon, Cohen's d_z, 95% CI
experiments/
  run_controlled_experiments_parallel.py   2- and 3-qubit suites, IBIP vs Sequential (5 seeds + 5-fold CV)
  run_20seed_verification.py               20-seed replication of the primary comparison
  run_4way_ablation.py                     Sequential / Random / Importance-Blocked / IBIP
  run_multi_biomedical_benchmarks.py       allocation strategies on the external datasets
  run_ranking_ablation.py                  four ranking criteria (10 seeds)
  run_classical_baselines.py               six classical models (5 seeds + 5-fold CV)
  run_threshold_analysis.py                   operating-threshold analysis (Table 9)
  analyze_topology_quantitatively.py          path length, entanglement entropy, gradient norms
  run_statistical_paired_resampling.py        OOF McNemar/Brier & 5x2 CV evaluation (Table 11)
  run_ranking_rigor_stability.py              deterministic OOF stability & 5-ranker sensitivity (Table 12)
  run_optimizer_gradient_verification.py      FD gradient check, SuperGD/Adam/SGD, init & HP sweeps (Table 13, Fig. 6)
  measure_computational_complexity.py         parameter counts, runtimes, inference latencies (Table 14)
  build_r2_academia_manuscript.py             generate R2 clean & subtly marked .docx manuscripts
  build_response_to_reviewers_r2.py           generate R2 response to reviewers (.md/.docx/.pdf)
  debug_iswap.py                              diagnostic for the version-1 iSWAP error
  make_revision_figures.py                    Figures 1, 3, 4, 5 of the revised manuscript
  generate_publication_figures.py             supplementary figures (ROC, confusion matrices)
  reproduce_original_paper.py                 reproduction of version-1 exploratory tables
results/
  tables/                                     per-seed, per-fold, summary, and external paired CSVs
  statistical_rigor/                          OOF and 5x2 CV JSON results
  ranking_rigor/                              stability and 5-ranker sensitivity JSON results
  optimizer_ablation/                         gradient check, optimizer, init, and HP sweep JSONs
  complexity/                                 computational complexity JSON/CSV benchmarks
  figures/revision/                           Figures 1, 3, 4, 5, 6 used in the manuscript
tests/
  test_revision_suite.py                      8 unit & rigor verification tests
paper/                                        R1 & R2 manuscripts and R2 response (.docx, .pdf)
```

---

## Reproducing the results

See *Reproducing every number in the R2 manuscript* above. Scripts in `experiments/` other than `r2_*.py` reproduce earlier versions.

## Notes on version 1

- **iSWAP:** the version-1 accuracy of 58.80% was an implementation error. The prototype code was not preserved. `experiments/debug_iswap.py` shows that a real-typed iSWAP matrix, whose *i* entries are zeroed so the gate is not unitary, produces a comparable collapse, whereas discarding the statevector's imaginary part does not.
- **IBIP vs sequential:** version 1 reported IBIP 97.02% vs Sequential 94.91% on WDBC. The rebuilt, matched pipeline does not reproduce that result; see the tables above.

## Citation

https://github.com/hubdk17/Breast_Cancer_QML-Wisconsin-
