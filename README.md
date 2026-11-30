# Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers

Reproducible code and results for the manuscript:

> **"Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis"**
> Daksh Kaila, Monika Aggarwal, Samya Muhuri. Revised submission to *Academia Quantum*.

The R2 revised manuscript is in [`paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.pdf`](paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.pdf) (Word version: `paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx`), the subtly highlighted marked copy is in [`paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.pdf`](paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.pdf) (`paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx`), and the point-by-point response is in [`paper/response_to_reviewers_R2.pdf`](paper/response_to_reviewers_R2.pdf). Every number and figure is generated from the result files in `results/tables/`, `results/statistical_rigor/`, `results/ranking_rigor/`, `results/optimizer_ablation/`, and `results/complexity/` by the scripts in `experiments/`.

---

## Overview

Quantum-inspired variational classifiers (QIVCs) compress many continuous features into a few simulated qubit registers. This repository studies two design choices under matched seeds, splits and paired statistics:

1. **Feature allocation:** which features feed which qubit. Four strategies are compared:
   - **Sequential:** original column order.
   - **Random:** random equal-sized groups.
   - **Importance-Blocked:** top-ranked features packed together on the first qubit.
   - **IBIP (Importance-Balanced Interleaved Projection):** ranked features dealt round-robin across qubits.
2. **Interaction topology:**
   - Two-qubit gates: SWAP, √SWAP, iSWAP, CNOT, Independent.
   - Three-qubit graphs: CNOT-Star, CNOT-Chain, CNOT-Ring, Full-Mesh, SWAP-Star, SWAP-Chain, Independent.

The model applies a classical non-linear projection φ_q = π·tanh(W_qᵀx_q/√d_q), then exact complex statevector simulation (encoding R_y(φ_q)R_z(e_q), the interaction layer, variational R_y(v_q)R_z(v_q)), Pauli-Z expectations and a linear–sigmoid readout. It is trained with BCE loss, shift-based gradient estimates and Superpositional Gradient Descent. The 3-qubit model has 40 trainable parameters. At this scale the model is classically computable; no quantum advantage is claimed.

---

## Key results (WDBC, from `results/tables/`)

**Primary comparison: 3-qubit CNOT-Star, IBIP vs Sequential**

| Protocol | IBIP accuracy (%) | Sequential accuracy (%) | Paired difference (IBIP − Seq) |
| :--- | :---: | :---: | :--- |
| 5 seeds | 95.26 ± 2.02 | 97.37 ± 2.24 | −2.11, p = 0.009 |
| 5-fold CV | 96.14 ± 2.28 | 97.54 ± 1.69 | — |
| 20 seeds (0–19) | 96.62 ± 1.69 | 97.68 ± 1.15 | −1.05 [−1.86, −0.25], p = 0.013; ROC-AUC difference n.s. (p = 0.455) |

On WDBC, sequential allocation, which puts the mean, standard-error and worst-value descriptors on separate qubits, is more accurate than IBIP.

**Four-way allocation ablation (CNOT-Star, 5 seeds)**

| Strategy | Sequential | Random | Importance-Blocked | IBIP |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy (%) | 97.37 ± 2.24 | 94.74 ± 2.24 | 92.81 ± 2.51 | 95.26 ± 2.95 |

On WDBC (5 seeds, Table 4), IBIP beats importance-blocking (+2.46 points, p = 0.108) but trails sequential allocation (−2.11 points, p = 0.024).

**Non-overlapping statistical tests on WDBC (CNOT-Star, exact PSR, Table 11):**
- **Paired OOF (`N = 569`, Malignant = positive):** IBIP and Sequential tied in overall accuracy at `97.19%` (McNemar `8 vs. 8`, `p = 1.0000`; IBIP detected `202/212` vs. `201/212` malignancies), and both outperformed Importance-Blocked (`95.43%`, McNemar `15 vs. 5`, `p = 0.0414`; Brier Wilcoxon `p < 0.0001`).
- **5×2 cross-validation (10 folds):** Sequential `97.79 ± 0.78%`, IBIP `96.38 ± 1.08%`, Importance-Blocked `94.69 ± 2.23%`; differences were non-significant once split variance was modeled (Alpaydın combined `F(10, 5) = 1.95`, `p = 0.239`).

**Leakage-free external benchmarks (CNOT-Star, Table 10):**
- **Parkinson's disease (5-fold subject-independent `StratifiedGroupKFold`, 195 recordings, 32 subject IDs):** removing subject leakage reduced RBF-SVM ROC-AUC from `0.915` to `0.6182`; IBIP (`80.36 ± 8.27%`) still exceeded Importance-Blocked (`76.37 ± 9.70%`; `+4.00`, `p = 0.387`) while Sequential reached `81.76 ± 6.08%` (`−1.40`, `p = 0.780`), with non-significant contrasts over 5 subject groups.
- **Cleveland heart disease (5 stratified splits, in-train `SimpleImputer(median)` and OOF XGBoost ranking):** IBIP (`76.07 ± 3.77%`) exceeded Importance-Blocked (`72.13 ± 6.96%`; `+3.93`, `p = 0.420`) and trailed Sequential (`81.64 ± 3.36%`; `−5.57`, `p = 0.087`).

**Gradient verification, optimizer ablation, ranking determinism, and complexity (Tables 12–14):**
- Expectation-level parameter-shift gradients (`exact` mode) match central finite differences to `1.93 × 10⁻¹⁰` (cosine similarity `1.000000`), compared with `0.105` scalar error (cosine `0.9545`) for R1's post-sigmoid shift estimator (`approx` mode).
- Across 5 WDBC seeds (Sequential CNOT-Star), SuperGD exact (`97.37 ± 1.75%`), SuperGD R1-shift (`97.37 ± 2.24%`), SGD (`97.37 ± 1.75%`), and Adam (`97.72 ± 1.00%`) all converge reliably.
- Single-threaded (`n_jobs=1`), merge-sort OOF XGBoost ranking is bit-identical across reruns (`0.0` max score diff), and IBIP achieves `95.26%–97.02%` accuracy (ROC-AUC `≥ 0.9897`) across five rankers.
- On WDBC split 42, 2Q/3Q QIVCs have `37/40` trainable parameters, `39.3–90.4 s` pure-NumPy CPU training time, and `150.2–229.2 µs/sample` single-sample inference latency (vs. `31` parameters and `0.0069–0.0183 s` training for linear models).

**Topologies.**
- Under IBIP, no entangling topology outperforms the uncoupled circuit (Independent 95.44%).
- CNOT-Ring degrades accuracy to about 81%.
- With exact complex simulation, iSWAP performs like the other exchange gates (95.96%).

**Classical baselines (same splits).**
- RBF-SVM 97.72 ± 1.59% and logistic regression 97.54 ± 1.69%.
- The best QIVC (Sequential CNOT-Chain, 97.72 ± 1.33%) matches but does not exceed the SVM.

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

Tested with Python 3.11.

```bash
git clone https://github.com/hubdk17/Breast_Cancer_QML-Wisconsin-.git
cd Breast_Cancer_QML-Wisconsin-
python -m venv venv && source venv/bin/activate   # Windows: .\venv\Scripts\activate
pip install -r requirements.txt

python data/download_all_biomedical_data.py
python experiments/run_classical_baselines.py
python experiments/run_controlled_experiments_parallel.py
python experiments/run_20seed_verification.py
python experiments/run_4way_ablation.py
python experiments/run_multi_biomedical_benchmarks.py
python experiments/run_ranking_ablation.py
python experiments/run_threshold_analysis.py
python experiments/analyze_topology_quantitatively.py
python experiments/run_statistical_paired_resampling.py
python experiments/run_ranking_rigor_stability.py
python experiments/run_optimizer_gradient_verification.py
python experiments/measure_computational_complexity.py
python experiments/make_revision_figures.py
python -m unittest tests/test_revision_suite.py -v
```

In R1, multithreaded permutation importance caused minor run-to-run variation in IBIP per-seed rankings; in R2, the deterministic single-threaded (`n_jobs=1`), merge-sort OOF XGBoost variant reproduces bit-identically across runs (`0.0` maximum score difference), while sequential allocation requires no ranking and always reproduces identically.

---

## Notes on version 1

- **iSWAP:** the version-1 accuracy of 58.80% was an implementation error. The prototype code was not preserved. `experiments/debug_iswap.py` shows that a real-typed iSWAP matrix, whose *i* entries are zeroed so the gate is not unitary, produces a comparable collapse, whereas discarding the statevector's imaginary part does not.
- **IBIP vs sequential:** version 1 reported IBIP 97.02% vs Sequential 94.91% on WDBC. The rebuilt, matched pipeline does not reproduce that result; see the tables above.

## Citation

https://github.com/hubdk17/Breast_Cancer_QML-Wisconsin-
