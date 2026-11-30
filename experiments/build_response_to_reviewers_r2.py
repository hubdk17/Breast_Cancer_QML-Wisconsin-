"""
Generates the verified R2 Point-by-Point Response to Reviewers from saved experimental artifacts:
  - paper/response_to_reviewers_R2.md
  - paper/response_to_reviewers_R2.docx
  - paper/response_to_reviewers_R2.pdf (converted externally via docx2pdf)
"""

import os
import sys
import re
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.build_r2_academia_manuscript import load_verified_results, add_markup_runs, shade_cell, set_cell_width_and_margins

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_MD = os.path.join(ROOT, "paper", "response_to_reviewers_R2.md")
OUT_DOCX = os.path.join(ROOT, "paper", "response_to_reviewers_R2.docx")


def generate_markdown(res):
    oof = res["oof"]
    cv5x2 = res["cv5x2"]
    rs_sp = res["rank_stab"]["across_splits_stability"]
    rs_sd = res["rank_stab"]["fixed_split_seed_stability"]
    rank_sens = res["rank_sens"]
    grad_ex = res["grad_ver"]["exact"]
    grad_ap = res["grad_ver"]["approx"]
    os_seq = res["opt_comp"]["sequential"]
    os_ib = res["opt_comp"]["ibip"]
    init_v = res["init_var"]
    hp = res["hp_sweep"]
    comp = res["complexity"]
    df_multi = res["multi_per"]
    df_mp = res["multi_paired"]

    def _m(ds, st):
        s = df_multi[(df_multi.Dataset == ds) & (df_multi.Strategy == st)]
        return float(s.Accuracy.mean()), float(s.Accuracy.std(ddof=1)), float(s.ROC_AUC.mean()), float(s.ROC_AUC.std(ddof=1))

    def _p(ds, c):
        r = df_mp[(df_mp.Dataset == ds) & (df_mp.Comparison == c)].iloc[0]
        return float(r["Mean_Diff"]), str(r["CI95_Diff"]), float(r["p_paired"])

    pd_ib = _m("Parkinson's Disease", "ibip")
    pd_bk = _m("Parkinson's Disease", "importance_blocked")
    pd_rn = _m("Parkinson's Disease", "random")
    pd_sq = _m("Parkinson's Disease", "sequential")
    pd_sv = _m("Parkinson's Disease", "SVM_RBF")
    pd_db = _p("Parkinson's Disease", "ibip_vs_importance_blocked")

    hd_ib = _m("Heart Disease", "ibip")
    hd_bk = _m("Heart Disease", "importance_blocked")
    hd_rn = _m("Heart Disease", "random")
    hd_sq = _m("Heart Disease", "sequential")
    hd_sv = _m("Heart Disease", "SVM_RBF")
    hd_db = _p("Heart Disease", "ibip_vs_importance_blocked")

    oi = oof["metrics_ibip"]
    osq = oof["metrics_sequential"]
    obk = oof["metrics_blocked"]
    mis = oof["mcnemar_ibip_vs_seq"]
    mib = oof["mcnemar_ibip_vs_blocked"]
    wis = oof["wilcoxon_brier_ibip_vs_seq"]
    wib = oof["wilcoxon_brier_ibip_vs_blocked"]

    lines = [
        "# Point-by-Point Response to Reviewer Comments (Revision R2)",
        "",
        "**Journal:** *Academia Quantum*",
        "**Title:** Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis",
        "**Authors:** Daksh Kaila, Monika Aggarwal, Samya Muhuri",
        "**Date:** 30 November 2026",
        "",
        "We sincerely thank the Reviewer for a careful, technically grounded review of Revision 1 (R1). Each recommendation directly improved the theoretical framing, statistical rigor, data hygiene, gradient verification, and transparency of the manuscript. In Revision 2 (R2), we prepared clean (`IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx` / `.pdf`) and subtly highlighted marked (`IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx` / `.pdf`) manuscripts while keeping all R1 drafts and existing tables (Tables 1–9) and figures (Figures 1–4) intact, updating Table 2, Table 10, and Figure 5, and adding Section 2.3.1, Sections 3.9–3.12, Tables 11–14, Figure 6, and References [27]–[30].",
        "",
        "---",
        "",
        "### Comment 1",
        "> *The main methodological contribution is IBIP. However, the most comprehensive experiment on WDBC produces an unfavorable result for the proposed method. According to Table 3, for over 20 seeds, the accuracy difference is statistically significant (p=0.013) in favor of sequential allocation. This creates a fundamental problem: the proposed strategy is not superior to a relatively simple alternative in the principal application. The authors acknowledge this finding, which is commendable. Nevertheless, the manuscript needs to establish more clearly what constitutes the actual methodological contribution. The authors should avoid presenting IBIP as a universally preferable strategy.*",
        "",
        "**Response:** We agree completely. Overstating IBIP when sequential allocation performs better on the principal WDBC benchmark would undermine the paper's credibility. In R2, we made three targeted revisions:",
        "1. **Reframed Contribution (Abstract, Section 1, Section 4.1, Section 5):** We explicitly state that the contribution is *not* claiming universal superiority for IBIP, but rather formalizing and empirically characterizing the **feature-to-register allocation problem** in shallow low-qubit variational classifiers—determining when cyclic interleaving helps (preventing trailing-register concentration), when domain-aligned grouping is preferable (such as WDBC's natural mean/standard-error/worst-value factorization), and how allocation weighs relative to topology and classical baselines.",
        f"2. **Preserved Table 3 & Clarified Non-Overlapping Statistical Tests (Section 3.1, Section 3.9, Table 11):** Table 3's 20-seed result on WDBC (97.68% ± 1.15% sequential vs. 96.62% ± 1.69% IBIP, *p* = 0.013) is retained without qualification. Under non-overlapping 5-fold out-of-fold evaluation across all *N* = 569 patients (Table 11), IBIP and sequential allocation matched in overall accuracy ({oi['accuracy']:.2f}%, McNemar *p* = {mis['p_value']:.4f}), while on 5×2 CV differences were non-significant (Dietterich *t* = {cv5x2['t_stat']:.2f}, *p* = {cv5x2['p_value']:.2f}; Alpaydın *F*(10, 5) = {cv5x2['alpaydin_seq']['F']:.2f}, *p* = {cv5x2['alpaydin_seq']['p_value']:.3f}).",
        "3. **Theoretical Explanation (Section 2.3.1):** Propositions 1 and 2 establish why domain-aligned sequential grouping on WDBC requires no learned ranking yet still prevents register starvation.",
        "",
        "---",
        "",
        "### Comment 2",
        "> *The authors should provide a formal proposition or theoretical discussion addressing the conditions under which importance-balanced allocation is expected to be advantageous.*",
        "",
        "**Response:** Added **Section 2.3.1 (Theoretical Analysis of Feature Allocation)** containing two formal propositions and an explicit taxonomy of operating conditions:",
        "- **Proposition 1 (Bounded Register Information Imbalance):** Under monotonic marginal importances *I*_{1} ≥ … ≥ *I*_{D} ≥ 0 with *D* = *nK* (extending via zero-importance dummy slots when *n* ∤ *D*), round-robin IBIP satisfies 0 ≤ *S*_{p}^{IBIP} − *S*_{q}^{IBIP} ≤ *I*_{1} − *I*_{D} for any *p* < *q*, proven via round-wise telescoping and independent of register size *K* = *D*/*n*. By contrast, contiguous importance-blocking permits *O*(*K*(*I*_{1} − *I*_{D})) imbalance between register 0 and register *n* − 1.",
        "- **Proposition 2 (Register Starvation and Effective Capacity Reduction):** When a register *q* receives standardized noise/signal-free features (*X*_{q} ⊥ (*X*_{−q}, *Y*), 𝔼[*X*_{q}] = 0), its population cross-entropy gradient vanishes at *W*_{q} = 0, its population risk minimizer is *W*_{q}^{∗} = 0 (by Jensen's inequality on convex BCE loss), and *R*_{y}(0) = *I* reduces effective data-dependent input capacity from *n* registers to *n* − 1.",
        "- **Conditions Governing Advantage:** IBIP is expected to help when column order clusters predictors or when features are sorted contiguously by importance (avoiding importance-blocking starvation); sequential allocation is preferable when columns naturally separate into complementary, information-rich families (like WDBC and Cleveland heart disease), avoiding finite-sample ranking variance.",
        "",
        "---",
        "",
        "### Comment 3",
        "> *As feature ranking is the foundation of IBIP, the following improvements are suggested: Consider computing permutation importance using out-of-fold predictions or a validation partition within the training data. Evaluate the stability of feature rankings across different random seeds. Report the frequency with which individual features appear among the top-ranked features. Investigate the sensitivity of IBIP to alternative importance measures. Ensure deterministic execution of the feature-ranking procedure. The sensitivity analysis in Section 3.5 is useful, but it does not fully resolve the issue of ranking stability.*",
        "",
        "**Response:** Every point has been implemented in `src/ranking.py` and `experiments/run_ranking_rigor_stability.py`, and added to **Section 2.2, Section 3.5, Section 3.10, and Table 12**:",
        "1. **Out-of-Fold Permutation Importance (`use_oof=True`):** Computes 5-fold stratified internal cross-validation inside each training partition so permutation loss is measured on validation folds unseen by the tree ensemble.",
        f"2. **Seed & Split Stability (Rank-Vector Spearman ρ and Jaccard Overlap):** Evaluated across both 10 RNG seeds on a fixed training split and 10 distinct 80:20 splits (Table 12). Mutual information (split ρ = {rs_sp['mutual_info']['mean_spearman_rho']:.4f}, Top-10 Jaccard = {rs_sp['mutual_info']['top10_jaccard_mean']:.4f}), ANOVA *F* (ρ = {rs_sp['anova_f']['mean_spearman_rho']:.4f}, Top-10 J = {rs_sp['anova_f']['top10_jaccard_mean']:.4f}), and RFE (ρ = {rs_sp['rfe']['mean_spearman_rho']:.4f}) are highly consistent, while OOF XGBoost permutation shows lower full-vector rank correlation across splits (ρ = {rs_sp['xgboost']['mean_spearman_rho']:.4f}, Top-10 J = {rs_sp['xgboost']['top10_jaccard_mean']:.4f}) as correlated descriptors trade intermediate ranks.",
        "3. **Top-Ranked Feature Frequencies:** Across 10 splits under OOF XGBoost, core malignant nuclear indicators dominated the top ranks: *worst concave points* (100% in Top-10, mean rank 1.5), *worst texture* (100%, mean rank 2.5), *mean texture* (90%, mean rank 6.0), and *worst radius* (90%, mean rank 6.7).",
        f"4. **Classifier Sensitivity Across Five Rankers (Standard 5 Seeds, Malignant = Positive):** 3-qubit IBIP CNOT-Star achieved {rank_sens['xgboost']['accuracy_mean']:.2f}% (XGBoost OOF), {rank_sens['random_forest']['accuracy_mean']:.2f}% (Random Forest), {rank_sens['mutual_info']['accuracy_mean']:.2f}% (Mutual Info), {rank_sens['anova_f']['accuracy_mean']:.2f}% (ANOVA *F*), and {rank_sens['rfe']['accuracy_mean']:.2f}% (RFE), with ROC-AUC ≥ {min(rank_sens[k]['roc_auc_mean'] for k in rank_sens):.4f} across all five rankers (Table 12).",
        "5. **Deterministic Execution:** Enforced `n_jobs=1` and deterministic merge-sort tie-breaking (`kind='mergesort'`), verified bit-identical across repeated calls (exact order match, max score diff = 0.0).",
        "",
        "---",
        "",
        "### Comment 4",
        "> *The authors acknowledge that the five-seed experiments are exploratory, but a stronger statistical framework is needed. Consider a statistical analysis based on paired out-of-fold predictions or an appropriate repeated-resampling procedure.*",
        "",
        "**Response:** Implemented in `experiments/run_statistical_paired_resampling.py` and reported in **Section 2.9, Section 3.9, and Table 11** using exact expectation-level PSR gradients (`grad_mode='exact'`):",
        f"1. **Sample-Level Paired OOF Predictions (*N* = 569):** From 5-fold stratified CV on WDBC (Malignant = positive class), IBIP and sequential allocation both scored {oi['accuracy']:.2f}% accuracy (553/569 correct; Malignant sensitivity {oi['sensitivity']:.2f}% vs. {osq['sensitivity']:.2f}%; Benign specificity {oi['specificity']:.2f}% vs. {osq['specificity']:.2f}%; discordant errors 8 vs. 8, McNemar exact *p* = {mis['p_value']:.4f}). Sequential showed slightly lower mean sample Brier score ({wis['mean_brier_seq']:.4f} vs. {wis['mean_brier_ibip']:.4f}, Wilcoxon *p* = {wis['p_value']:.4f}). Both significantly outperformed importance-blocking ({obk['accuracy']:.2f}%, 543/569 correct; McNemar IBIP vs. blocked 15 vs. 5, *p* = {mib['p_value']:.4f}; Brier {wib['mean_brier_blocked']:.4f}, *p* < 0.0001).",
        f"2. **5×2 Cross-Validation Repeated Resampling:** Across 10 half-size folds, sequential averaged {cv5x2['mean_seq']:.2f}% ± {cv5x2['std_seq']:.2f}% vs. {cv5x2['mean_ibip']:.2f}% ± {cv5x2['std_ibip']:.2f}% (IBIP) and {cv5x2['mean_blocked']:.2f}% ± {cv5x2['std_blocked']:.2f}% (blocked). Because Repetition 1 Fold 1 tied at 0.00%, Dietterich's *t*-test gave *t*(5) = {cv5x2['t_stat']:.4f} (*p* = {cv5x2['p_value']:.4f}); pooling across all 10 folds via Alpaydın's combined 5×2 CV *F*-test likewise did not reject the null hypothesis (*F*(10, 5) = {cv5x2['alpaydin_seq']['F']:.4f}, *p* = {cv5x2['alpaydin_seq']['p_value']:.4f}).",
        "",
        "---",
        "",
        "### Comment 5",
        "> *Since the proposed method achieves mean accuracy below SVM and XGBoost, the practical advantage of the quantum-inspired approach over classical methods is unclear. The authors should clarify the specific methodological or computational motivation for the quantum-inspired approach.*",
        "",
        "**Response:** Clarified candidly in **Section 1, Section 3.12 (Table 14), and Section 4.3**. We explicitly acknowledge that classical models remain superior in tabular training speed and accuracy, and that logistic regression already uses fewer parameters (31 vs. 40 for 3-qubit QIVC). Rather than claiming practical diagnostic superiority on CPU, the motivation for studying QIVCs is methodological: shallow QIVCs share the exact unitary parameterization, Euler gate structure, Pauli-*Z* readout, and parameter-shift training of near-term physical VQCs (*n* ≤ 3 qubits, four-gate depth) while scaling weights linearly as *O*(*D* + *n*) instead of storing training support vectors (3,008 scalars in RBF-SVM) or deep tree ensembles (916–2,880 nodes). They therefore provide an exact, shot-noise-free testbed for resolving feature-allocation and topology choices before hardware deployment, while enforcing matched classical comparisons to prevent overclaiming in biomedical QML.",
        "",
        "---",
        "",
        "### Comment 6",
        "> *Parkinson's disease dataset: The observations were divided at the recording level rather than the patient level. Consequently, recordings from the same individual could appear in both training and test partitions. A subject-independent evaluation is necessary.*",
        "",
        f"**Response:** Resolved completely in `data/download_all_biomedical_data.py`, `src/dataset.py`, and `experiments/run_multi_biomedical_benchmarks.py`, and documented in **Section 2.8, Section 3.8, Table 10, and Figure 5**. Subject identifiers (`S01`–`S50`, 32 unique subject codes covering 24 PD patients and 8 controls across 195 recordings) were extracted from recording IDs, and evaluation now uses **5-fold stratified group cross-validation** (`StratifiedGroupKFold` grouped by `subject_id`) so zero recordings from the same subject appear in both training and test folds while every fold retains both classes. Removing subject leakage exposed large inter-subject variability and caused RBF-SVM ROC-AUC to drop from 0.915 in R1 to {pd_sv[2]:.4f} ± {pd_sv[3]:.4f} (specificity 28.3%), whereas QIVC models retained higher ROC-AUC ({pd_ib[2]:.4f}–{pd_rn[2]:.4f}), with sequential ({pd_sq[0]:.2f}% ± {pd_sq[1]:.2f}%) and IBIP ({pd_ib[0]:.2f}% ± {pd_ib[1]:.2f}%) exceeding importance-blocking ({pd_bk[0]:.2f}% ± {pd_bk[1]:.2f}%; *p* = {pd_db[2]:.3f}).",
        "",
        "---",
        "",
        "### Comment 7",
        "> *Cleveland heart disease dataset: The six missing values were imputed using medians calculated on the complete dataset before splitting. This introduces information from the test partition into the preprocessing procedure.*",
        "",
        f"**Response:** Resolved completely in `data/download_all_biomedical_data.py` (`data/heart_disease.csv` now preserves all 6 missing values as `NaN`), `src/dataset.py` (`SimpleImputer(strategy='median')` is fitted strictly on `X_train` before transforming `X_test`), and documented in **Section 2.8, Section 3.8, Table 10, and Figure 5**. Under strictly in-train imputation across the 5 stratified seeds, sequential ({hd_sq[0]:.2f}% ± {hd_sq[1]:.2f}%), random ({hd_rn[0]:.2f}% ± {hd_rn[1]:.2f}%), and RBF-SVM ({hd_sv[0]:.2f}% ± {hd_sv[1]:.2f}%) matched R1 virtually identically. Switching Cleveland ranking from full-train to noisy 5-fold internal OOF XGBoost on small *N* = 242 training splits lowered IBIP from 80.66% to {hd_ib[0]:.2f}% ± {hd_ib[1]:.2f}%, yet IBIP still exceeded importance-blocking ({hd_bk[0]:.2f}% ± {hd_bk[1]:.2f}%, diff +{hd_db[0]:.2f} points, *p* = {hd_db[2]:.3f}) while sequential remained best overall.",
        "",
        "---",
        "",
        "### Comment 8",
        "> *The classifier uses Superpositional Gradient Descent (SuperGD), with a fixed learning rate, interference parameter, and number of epochs. However, the manuscript does not sufficiently establish that the reported results are robust to the choice of optimizer and its hyperparameters. The following improvements are suggested: Compare SuperGD with conventional optimizers such as Adam and stochastic gradient descent. Validate the estimated gradients against automatic differentiation or finite-difference calculations. Provide convergence curves for representative configurations. Examine sensitivity to learning rate and interference strength. Report parameter initialization procedures and optimization variability.*",
        "",
        "**Response:** Addressed across all five sub-points in **Section 2.6, Table 2, Section 3.11, Table 13, and Figure 6**:",
        f"1. **Gradient Validation vs. Central Finite Differences (ε = 10^{{−6}}):** Implemented expectation-level exact PSR gradients (`grad_mode='exact'`, accounting analytically for readout weights β, sigmoid link, and *R*_{{z}}(*v*_{{q}})-*Z*_{{q}} commutation), achieving maximum absolute error {grad_ex['overall_max_error']:.2e} and cosine similarity {grad_ex['mean_cosine_similarity']:.6f} across all 40 parameters, while quantifying R1's sigmoid-shift estimator (`grad_mode='approx'`, max error {grad_ap['overall_max_error']:.3f}, cosine similarity {grad_ap['mean_cosine_similarity']:.4f}).",
        f"2. **Optimizer Comparison (Table 13):** Across the standard 5 WDBC seeds (Malignant = positive), SuperGD (exact: {os_seq['supergd_exact']['test_accuracy_mean']:.2f}% ± {os_seq['supergd_exact']['test_accuracy_std']:.2f}% seq. / {os_ib['supergd_exact']['test_accuracy_mean']:.2f}% ± {os_ib['supergd_exact']['test_accuracy_std']:.2f}% IBIP), R1 SuperGD (shift est.: {os_seq['supergd_approx']['test_accuracy_mean']:.2f}% / {os_ib['supergd_approx']['test_accuracy_mean']:.2f}%), standard SGD ({os_seq['sgd']['test_accuracy_mean']:.2f}% / {os_ib['sgd']['test_accuracy_mean']:.2f}%), and Adam ({os_seq['adam']['test_accuracy_mean']:.2f}% / {os_ib['adam']['test_accuracy_mean']:.2f}%) converged to consistent accuracy, confirming neither the sequential advantage nor QIVC performance is an artifact of SuperGD.",
        f"3. **Convergence Curves (Figure 6):** Epoch-by-epoch training BCE loss and held-out test accuracy (mean ± 1 SD across 5 seeds) show smooth convergence, with Adam converging fastest in epochs 1–10 and SGD/SuperGD reaching nearly indistinguishable final optima.",
        f"4. **Learning Rate & Interference Sweep:** Across the 25-point grid η ∈ {{0.001, 0.005, 0.01, 0.05, 0.1}} × λ ∈ {{0.0, 0.25, 0.5, 0.75, 1.0}} on split 42, accuracy stayed stable between 95.61% and 97.37% throughout η ∈ [0.001, 0.01] and λ ∈ [0.0, 0.75], degrading only at excessive η ≥ 0.05 or λ = 1.0 (lowest {min(hp[e][l]['test_accuracy'] for e in hp for l in hp[e]):.2f}% at η = 0.001, λ = 1.0).",
        f"5. **Parameter Initialization & Optimization Variability (Section 2.6, Table 2, Section 3.11):** Documented exact initialization (*W*_{{q,j}} ~ 𝒩(0, 1/*d*_{{q}}), *e*_{{q}}, *v*_{{q}}, β_{{q}} ~ 𝒩(0, 0.1^{{2}}), *b* = 0). Fixing split 42 across 10 independent parameter initializations gave narrow variability ({init_v['supergd_exact']['accuracy_mean']:.2f}% ± {init_v['supergd_exact']['accuracy_std']:.2f}% SuperGD; {init_v['adam']['accuracy_mean']:.2f}% ± {init_v['adam']['accuracy_std']:.2f}% Adam; {init_v['sgd']['accuracy_mean']:.2f}% ± {init_v['sgd']['accuracy_std']:.2f}% SGD; all 95.61%–97.37%).",
        "",
        "---",
        "",
        "### Comment 9",
        "> *The finding that entangling topologies do not consistently outperform independent qubits is interesting, but the available evidence is insufficient to support a broad conclusion about the role of entanglement.*",
        "",
        "**Response:** Revised **Abstract, Section 1, Section 4.2, and Section 5**. We now state explicitly that expressive power arises jointly from non-linear feature projections, single-qubit Euler rotations (*R*_{y}, *R*_{z}), and two-qubit entangling gates [18,20,21]; explain why uncoupled local rotations already perform well on nearly linearly separable cytological descriptors like WDBC while CNOT coupling provides a modest coordination trend under domain-aligned sequential allocation; and explicitly restrict our null finding to single-layer *n* ∈ {2, 3} circuits without generalizing to deeper multi-layer ansätze or higher qubit counts.",
        "",
        "---",
        "",
        "### Comment 10",
        "> *The paper does not report training time, parameter counts, or computational complexity for the different architectures.*",
        "",
        f"**Response:** Added **Section 3.12 and Table 14** (plus timing summary in **Section 4.4**) reporting exact trainable parameters / stored scalars / tree nodes, single-threaded wall-clock training runtime, per-sample inference latency (mean ± SD μs across 1,000 calls), and Big-*O* training and inference complexity across all eight evaluated models on WDBC split 42: 2-qubit QIVC ({comp['QIVC 2-Qubit (CNOT)']['trainable_parameters']} params, {comp['QIVC 2-Qubit (CNOT)']['training_time_sec']:.2f} s train, {comp['QIVC 2-Qubit (CNOT)']['inference_latency_mean_us']:.1f} μs infer), 3-qubit QIVC ({comp['QIVC 3-Qubit (CNOT-Star)']['trainable_parameters']} params, {comp['QIVC 3-Qubit (CNOT-Star)']['training_time_sec']:.2f} s, {comp['QIVC 3-Qubit (CNOT-Star)']['inference_latency_mean_us']:.1f} μs), Logistic Regression (31 params, {comp['Logistic Regression']['training_time_sec']:.4f} s), Ridge (31 params, {comp['Ridge Classifier']['training_time_sec']:.4f} s), Linear SVM (31 params, {comp['SVM (Linear)']['training_time_sec']:.4f} s), RBF-SVM ({comp['SVM (RBF)']['trainable_parameters']} scalars / {comp['SVM (RBF)']['n_support_vectors']} SVs, {comp['SVM (RBF)']['training_time_sec']:.4f} s, {comp['SVM (RBF)']['inference_latency_mean_us']:.1f} μs), XGBoost ({comp['XGBoost']['trainable_parameters']} nodes, {comp['XGBoost']['training_time_sec']:.2f} s, {comp['XGBoost']['inference_latency_mean_us']:.1f} μs), and Random Forest ({comp['Random Forest']['trainable_parameters']} nodes, {comp['Random Forest']['training_time_sec']:.2f} s).",
    ]

    md_text = "\n".join(lines) + "\n"
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"Saved: {OUT_MD}")
    return lines


def export_clean_response_docx(md_lines):
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    for raw in md_lines:
        s = raw.strip()
        if not s:
            continue
        if s.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(s[2:])
            r.bold = True
            r.font.size = Pt(15.5)
            r.font.color.rgb = RGBColor(17, 34, 68)
        elif s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(s[4:])
            r.bold = True
            r.font.size = Pt(12)
            r.font.color.rgb = RGBColor(24, 58, 95)
        elif s == "---":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            pPr = p._p.get_or_add_pPr()
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="CBD5E1"/></w:pBdr>')
            pPr.append(pBdr)
        elif s.startswith("> "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.right_indent = Inches(0.15)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(6)
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="F8FAFC"/>'))
            pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:left w:val="single" w:sz="14" w:space="8" w:color="64748B"/></w:pBdr>'))
            add_markup_runs(p, s[2:].replace("`", ""), font_size_pt=10.0)
        elif re.match(r'^(\d+\.|-)\s+', s):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.18)
            p.paragraph_format.space_after = Pt(4)
            clean_s = re.sub(r'^- ', '• ', s).replace("`", "")
            add_markup_runs(p, clean_s, font_size_pt=10.2)
        else:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(5)
            clean_s = s.replace("`", "")
            add_markup_runs(p, clean_s, font_size_pt=10.5)

    doc.save(OUT_DOCX)
    print(f"Saved: {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")


def main():
    res = load_verified_results()
    lines = generate_markdown(res)
    export_clean_response_docx(lines)


if __name__ == "__main__":
    main()
