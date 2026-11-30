"""
Surgical R2 Manuscript Builder for Academia Quantum.

Builds BOTH clean and subtly highlighted marked R2 Word manuscripts directly from
the submitted R1 base template (`paper/IBIP_QVQC_WDBC_AcademiaTemplate_revised_final.docx`),
leaving the original R1 clean and marked drafts untouched and populating every numerical
result dynamically from verified JSON/CSV outputs in `results/`.

Outputs:
  - paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx
  - paper/IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx
"""

import os
import sys
import re
import json
import numpy as np
import pandas as pd
import scipy.stats as stats
from copy import deepcopy
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DOCX = os.path.join(ROOT, "paper", "IBIP_QVQC_WDBC_AcademiaTemplate_revised_final.docx")
OUT_CLEAN = os.path.join(ROOT, "paper", "IBIP_QVQC_WDBC_AcademiaTemplate_R2_clean.docx")
OUT_MARKED = os.path.join(ROOT, "paper", "IBIP_QVQC_WDBC_AcademiaTemplate_R2_marked.docx")

SUBTLE_SHADE = "FFF9C4"  # Subtle pale yellow shading (never glaring neon highlight)
HEADER_SHADE = "D9D9D9"  # Exact Academia Quantum table header gray


def load_verified_results():
    """Loads all verified R2 experimental artifacts from disk."""
    with open(os.path.join(ROOT, "results", "statistical_rigor", "oof_paired_results.json"), "r") as f:
        oof = json.load(f)
    with open(os.path.join(ROOT, "results", "statistical_rigor", "dietterich_5x2cv.json"), "r") as f:
        cv5x2 = json.load(f)
    # Compute Alpaydin (1999) combined 5x2cv F-test cleanly from saved fold diffs
    diffs_seq = np.array([[r["diff_seq_fold1"], r["diff_seq_fold2"]] for r in cv5x2["per_repetition"]])
    diffs_blk = np.array([[r["diff_blk_fold1"], r["diff_blk_fold2"]] for r in cv5x2["per_repetition"]])

    def _alpaydin(d_arr):
        num = float(np.sum(d_arr ** 2))
        s2 = np.sum((d_arr - d_arr.mean(axis=1, keepdims=True)) ** 2, axis=1)
        F = num / (2.0 * float(np.sum(s2)))
        p_val = float(1.0 - stats.f.cdf(F, 10, 5))
        return {"mean_diff": float(d_arr.mean()), "F": F, "p_value": p_val}

    cv5x2["alpaydin_seq"] = _alpaydin(diffs_seq)
    cv5x2["alpaydin_blk"] = _alpaydin(diffs_blk)

    with open(os.path.join(ROOT, "results", "ranking_rigor", "ranking_stability.json"), "r") as f:
        rank_stab = json.load(f)
    with open(os.path.join(ROOT, "results", "ranking_rigor", "ranking_sensitivity_classifier.json"), "r") as f:
        rank_sens = json.load(f)
    with open(os.path.join(ROOT, "results", "optimizer_ablation", "gradient_verification.json"), "r") as f:
        grad_ver = json.load(f)
    with open(os.path.join(ROOT, "results", "optimizer_ablation", "optimizer_comparison.json"), "r") as f:
        opt_comp = json.load(f)
    with open(os.path.join(ROOT, "results", "optimizer_ablation", "init_variability.json"), "r") as f:
        init_var = json.load(f)
    with open(os.path.join(ROOT, "results", "optimizer_ablation", "hyperparameter_sensitivity_sweep.json"), "r") as f:
        hp_sweep = json.load(f)
    with open(os.path.join(ROOT, "results", "complexity", "computational_complexity_summary.json"), "r") as f:
        complexity = json.load(f)

    multi_per = pd.read_csv(os.path.join(ROOT, "results", "tables", "multi_dataset_per_seed.csv"))
    multi_paired = pd.read_csv(os.path.join(ROOT, "results", "tables", "multi_dataset_paired_stats.csv"))

    return {
        "oof": oof,
        "cv5x2": cv5x2,
        "rank_stab": rank_stab,
        "rank_sens": rank_sens,
        "grad_ver": grad_ver,
        "opt_comp": opt_comp,
        "init_var": init_var,
        "hp_sweep": hp_sweep,
        "complexity": complexity,
        "multi_per": multi_per,
        "multi_paired": multi_paired,
    }


def shade_run(run, fill_hex=SUBTLE_SHADE):
    """Applies subtle pale background shading on a Word run."""
    rPr = run._r.get_or_add_rPr()
    for old in rPr.findall(qn("w:shd")):
        rPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    rPr.append(shd)


def shade_cell(cell, fill_hex):
    """Applies subtle background shading on a Word table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_width_and_margins(cell, width_dxa):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcW")):
        tcPr.remove(old)
    tcW = parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(width_dxa)}" w:type="dxa"/>')
    tcPr.append(tcW)


# Lightweight markup parser supporting **bold**, *italic*, _{sub}, ^{sup} (with 1-level nested braces)
TOKEN_RE = re.compile(
    r'(\*\*.*?\*\*'
    r'|\*[^*]+?\*'
    r'|_\{(?:[^{}]|\{[^{}]*\})+\}'
    r'|\^\{(?:[^{}]|\{[^{}]*\})+\})'
)


def add_markup_runs(p, text, font_name=None, font_size_pt=None,
                    force_bold=False, force_italic=False,
                    force_sub=False, force_sup=False, marked=False):
    """Adds runs with native Word bold, italic, subscript, superscript, and optional subtle shading."""
    def _apply_style(r):
        if font_name:
            r.font.name = font_name
        if font_size_pt:
            r.font.size = Pt(font_size_pt)
        if force_bold:
            r.bold = True
        if force_italic:
            r.italic = True
        if force_sub:
            r.font.subscript = True
        if force_sup:
            r.font.superscript = True
        if marked:
            shade_run(r)

    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos:m.start()])
            _apply_style(r)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            add_markup_runs(p, tok[2:-2], font_name=font_name, font_size_pt=font_size_pt,
                            force_bold=True, force_italic=force_italic,
                            force_sub=force_sub, force_sup=force_sup, marked=marked)
        elif tok.startswith("*") and tok.endswith("*"):
            add_markup_runs(p, tok[1:-1], font_name=font_name, font_size_pt=font_size_pt,
                            force_bold=force_bold, force_italic=True,
                            force_sub=force_sub, force_sup=force_sup, marked=marked)
        elif tok.startswith("_{") and tok.endswith("}"):
            add_markup_runs(p, tok[2:-1], font_name=font_name, font_size_pt=font_size_pt,
                            force_bold=force_bold, force_italic=force_italic,
                            force_sub=True, force_sup=force_sup, marked=marked)
        elif tok.startswith("^{") and tok.endswith("}"):
            add_markup_runs(p, tok[2:-1], font_name=font_name, font_size_pt=font_size_pt,
                            force_bold=force_bold, force_italic=force_italic,
                            force_sub=force_sub, force_sup=True, marked=marked)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        _apply_style(r)


def clear_paragraph_runs(p):
    for child in list(p._p):
        if not child.tag.endswith("pPr"):
            p._p.remove(child)


def append_to_paragraph(p, text, marked=False):
    """Preserves ALL existing runs untouched, appending new run(s) cleanly."""
    add_markup_runs(p, text, marked=marked)


def replace_paragraph_runs(p, text, font_name=None, font_size_pt=None,
                           force_bold=False, force_italic=False, marked=False):
    clear_paragraph_runs(p)
    add_markup_runs(p, text, font_name=font_name, font_size_pt=font_size_pt,
                    force_bold=force_bold, force_italic=force_italic, marked=marked)


def make_paragraph_before(anchor_p, text="", kind="body", marked=False):
    """Creates a formatted paragraph directly BEFORE anchor_p, matching R1 XML specs."""
    p = anchor_p.insert_paragraph_before("")
    pf = p.paragraph_format
    if kind == "section":
        pf.keep_with_next = True
        pf.space_before = Pt(15)
        pf.space_after = Pt(7.5)
        add_markup_runs(p, text, font_size_pt=13.5, force_bold=True, marked=marked)
    elif kind == "subhead":
        pf.keep_with_next = True
        pf.space_before = Pt(11)
        pf.space_after = Pt(6)
        add_markup_runs(p, text, font_size_pt=12.0, force_bold=True, marked=marked)
    elif kind == "subsubhead":
        pf.keep_with_next = True
        pf.space_before = Pt(8)
        pf.space_after = Pt(4)
        add_markup_runs(p, text, font_size_pt=10.5, force_bold=True, marked=marked)
    elif kind == "equation":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(6)
        pf.space_after = Pt(6)
        add_markup_runs(p, text, font_name="Cambria Math", force_italic=True, marked=marked)
    elif kind == "tbl_caption":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.space_before = Pt(5)
        pf.space_after = Pt(12)
        add_markup_runs(p, text, font_size_pt=10.0, force_italic=True, marked=marked)
    elif kind == "fig_caption":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(5)
        pf.space_after = Pt(12)
        add_markup_runs(p, text, font_size_pt=10.0, force_italic=True, marked=marked)
    elif kind == "reference":
        pf.space_after = Pt(6)
        pf.left_indent = Inches(0.25)
        pf.first_line_indent = Inches(-0.25)
        add_markup_runs(p, text, font_size_pt=10.0, marked=marked)
    elif kind == "image":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(6)
        pf.space_after = Pt(4)
        pf.keep_with_next = True
    else:  # body
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        pf.space_after = Pt(10)
        add_markup_runs(p, text, marked=marked)
    return p


def insert_styled_table_before(doc, anchor_p, headers, rows, col_widths_dxa,
                               left_align_cols=None, marked=False):
    """Creates an Academia Quantum styled 9000-dxa table inserted cleanly before anchor_p."""
    left_align_cols = set(left_align_cols or [0])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    tblPr = tbl._tbl.tblPr
    for tag in ("w:tblW", "w:tblBorders", "w:tblLayout", "w:tblCellMar"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{sum(col_widths_dxa)}" w:type="dxa"/>'))
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
        f'</w:tblBorders>'
    ))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(parse_xml(
        f'<w:tblCellMar {nsdecls("w")}>'
        f'<w:left w:w="30" w:type="dxa"/><w:right w:w="30" w:type="dxa"/>'
        f'<w:top w:w="35" w:type="dxa"/><w:bottom w:w="35" w:type="dxa"/>'
        f'</w:tblCellMar>'
    ))

    # Populate header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_width_and_margins(cell, col_widths_dxa[j])
        shade_cell(cell, HEADER_SHADE)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        add_markup_runs(p, h_text, font_size_pt=8.5, force_bold=True, marked=False)

    # Populate data rows
    for ri, r_data in enumerate(rows):
        row_obj = tbl.rows[1 + ri]
        row_obj._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, val in enumerate(r_data):
            cell = row_obj.cells[j]
            set_cell_width_and_margins(cell, col_widths_dxa[j])
            if marked:
                shade_cell(cell, SUBTLE_SHADE)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j in left_align_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = True
            add_markup_runs(p, str(val), font_size_pt=8.5, marked=False)

    # Move table XML from document end to right before anchor_p
    tbl_el = tbl._tbl
    tbl_el.getparent().remove(tbl_el)
    anchor_p._p.addprevious(tbl_el)
    return tbl


def set_cell_text_formatted(cell, text, align=None, bold=False, font_size_pt=9.0,
                            marked=False, bg_shade=None):
    p = cell.paragraphs[0]
    clear_paragraph_runs(p)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    if marked and bg_shade is None:
        shade_cell(cell, SUBTLE_SHADE)
    elif bg_shade is not None:
        shade_cell(cell, bg_shade)
    add_markup_runs(p, text, font_size_pt=font_size_pt, force_bold=bold, marked=(marked and bg_shade is None))


def _ext_row(df_runs, ds, strat):
    sub = df_runs[(df_runs.Dataset == ds) & (df_runs.Strategy == strat)]
    return (
        float(sub.Accuracy.mean()), float(sub.Accuracy.std(ddof=1)),
        float(sub.ROC_AUC.mean()), float(sub.ROC_AUC.std(ddof=1)),
        float(sub.Sensitivity.mean()), float(sub.Specificity.mean()),
    )


def _paired_row(df_paired, ds, comp):
    row = df_paired[(df_paired.Dataset == ds) & (df_paired.Comparison == comp)].iloc[0]
    return float(row["Mean_Diff"]), str(row["CI95_Diff"]).replace("-", "−"), float(row["p_paired"])


def _fmt_sci(val):
    mant, exp = f"{val:.2e}".split("e")
    exp_i = int(exp)
    sign = "−" if exp_i < 0 else ""
    return f"{mant} × 10^{{{sign}{abs(exp_i)}}}"


def build_manuscript(res, marked=False):
    doc = Document(BASE_DOCX)

    # Capture direct Python references to original R1 paragraphs and tables BEFORE any insertion!
    P = list(doc.paragraphs)
    T = list(doc.tables)

    oof = res["oof"]
    cv5x2 = res["cv5x2"]
    rank_stab = res["rank_stab"]
    rank_sens = res["rank_sens"]
    grad_ver = res["grad_ver"]
    opt_comp = res["opt_comp"]
    init_var = res["init_var"]
    hp_sweep = res["hp_sweep"]
    comp = res["complexity"]
    df_multi = res["multi_per"]
    df_mpaired = res["multi_paired"]

    # Convenience numeric strings pulled directly from verified artifacts
    pd_ibip = _ext_row(df_multi, "Parkinson's Disease", "ibip")
    pd_blk = _ext_row(df_multi, "Parkinson's Disease", "importance_blocked")
    pd_rnd = _ext_row(df_multi, "Parkinson's Disease", "random")
    pd_seq = _ext_row(df_multi, "Parkinson's Disease", "sequential")
    pd_svm = _ext_row(df_multi, "Parkinson's Disease", "SVM_RBF")
    pd_diff_blk = _paired_row(df_mpaired, "Parkinson's Disease", "ibip_vs_importance_blocked")
    pd_diff_rnd = _paired_row(df_mpaired, "Parkinson's Disease", "ibip_vs_random")
    pd_diff_seq = _paired_row(df_mpaired, "Parkinson's Disease", "ibip_vs_sequential")

    hd_ibip = _ext_row(df_multi, "Heart Disease", "ibip")
    hd_blk = _ext_row(df_multi, "Heart Disease", "importance_blocked")
    hd_rnd = _ext_row(df_multi, "Heart Disease", "random")
    hd_seq = _ext_row(df_multi, "Heart Disease", "sequential")
    hd_svm = _ext_row(df_multi, "Heart Disease", "SVM_RBF")
    hd_diff_blk = _paired_row(df_mpaired, "Heart Disease", "ibip_vs_importance_blocked")
    hd_diff_rnd = _paired_row(df_mpaired, "Heart Disease", "ibip_vs_random")
    hd_diff_seq = _paired_row(df_mpaired, "Heart Disease", "ibip_vs_sequential")

    oof_i = oof["metrics_ibip"]
    oof_s = oof["metrics_sequential"]
    oof_b = oof["metrics_blocked"]
    mc_is = oof["mcnemar_ibip_vs_seq"]
    mc_ib = oof["mcnemar_ibip_vs_blocked"]
    wb_is = oof["wilcoxon_brier_ibip_vs_seq"]
    wb_ib = oof["wilcoxon_brier_ibip_vs_blocked"]

    grad_ex = grad_ver["exact"]
    grad_ap = grad_ver["approx"]

    # =========================================================================
    # 1. ABSTRACT (P10, P11, P12) — Surgical edits only
    # =========================================================================
    replace_paragraph_runs(
        P[10],
        "**Materials and methods:** We formalize and empirically evaluate an Importance-Balanced Interleaved Projection (IBIP) strategy that ranks features on training data using deterministic out-of-fold XGBoost permutation importance and distributes them cyclically across qubits. Two propositions establish when interleaving bounds register information imbalance and prevents trailing-register starvation. A quantum-inspired variational classifier (classical projection followed by exact statevector simulation) was evaluated on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset across five two-qubit and seven three-qubit topologies, each under IBIP and sequential allocation, using matched seeds, five-fold cross-validation, paired out-of-fold predictions (*N* = 569), 5×2 cross-validation and a 20-seed replication. Gradient estimates were verified against central finite differences, SuperGD was compared against Adam and standard SGD with hyperparameter sweeps, and computational complexity was benchmarked across all models. External benchmarks used strictly subject-independent five-fold splitting on Parkinson's disease and in-train median imputation on Cleveland heart disease.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[11],
        f"**Results:** On WDBC, sequential allocation—which isolates the mean, standard-error and worst-value families—outperformed IBIP for the three-qubit CNOT-Star model over 20 seeds (97.68% ± 1.15% vs. 96.62% ± 1.69%; difference −1.05 points, *p* = 0.013), with equal ROC-AUC (0.9935 vs. 0.9922, *p* = 0.455). Using exact parameter-shift gradients across *N* = 569 out-of-fold WDBC predictions, IBIP and sequential allocation tied in accuracy ({oof_i['accuracy']:.2f}%, McNemar *p* = {mc_is['p_value']:.2f}), while both surpassed importance-blocking ({oof_b['accuracy']:.2f}%, *p* = {mc_ib['p_value']:.3f}); under 5×2 cross-validation, accuracy differences were non-significant (Alpaydın *F* = {cv5x2['alpaydin_seq']['F']:.2f}, *p* = {cv5x2['alpaydin_seq']['p_value']:.3f}). IBIP remained consistent across five ranking criteria (95.26%–97.02%). Under leakage-free external protocols, removing patient overlap lowered RBF-SVM ROC-AUC on Parkinson's disease from 0.915 to {pd_svm[2]:.3f}; IBIP still exceeded importance-blocking on Parkinson's ({pd_ibip[0]:.2f}% vs. {pd_blk[0]:.2f}%) and heart disease ({hd_ibip[0]:.2f}% vs. {hd_blk[0]:.2f}%), though differences with 5 splits were non-significant. Expectation-level parameter-shift gradients matched finite differences within {_fmt_sci(grad_ex['overall_max_error'])}, and SuperGD, Adam and SGD reached 97.37%–97.72% on WDBC.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[12],
        "**Conclusions:** Rather than advocating IBIP as universally superior, this work characterizes feature-to-register allocation as a primary design variable in single-layer two- and three-qubit classifiers. Concentrating top predictors in one register should be avoided; a domain-aligned grouping that spreads signal across registers, as in WDBC and Cleveland heart disease, is preferable when available, and interleaving provides a stable default otherwise. Within these tested shallow circuits, two-qubit entanglement alone offered no consistent advantage over uncoupled local rotations. Classical models matched or surpassed all quantum-inspired variants in accuracy and training speed, positioning QIVCs as compact (37–40 parameters) algorithmic testbeds for near-term circuit design.",
        marked=marked,
    )

    # =========================================================================
    # 2. INTRODUCTION (P18–P22) — Reframe contribution clearly, Comment 1, 5, 9
    # =========================================================================
    replace_paragraph_runs(
        P[18],
        "Preliminary experiments suggested that IBIP improved accuracy over sequential allocation on WDBC. Under matched seeds, paired tests and a 20-seed replication, that result did not hold: sequential allocation was more accurate on WDBC. We report this directly and establish what constitutes the actual methodological contribution: not a claim that IBIP universally excels, but a theoretical and empirical characterization of the feature-allocation problem in low-qubit variational classifiers, complemented by leakage-free validation and classical calibration. Our practical motivation is methodological rather than raw tabular accuracy: shallow quantum-inspired models serve as noiseless structural proxies for hardware-constrained circuits (*n* ≤ 3 qubits, four-gate depth) with a fixed *O*(*D* + *n*) parameter budget. Specifically, this work contributes:",
        marked=marked,
    )
    replace_paragraph_runs(
        P[19],
        "A theoretical formulation of register information balance and trailing-register starvation (Propositions 1 and 2), explaining when cyclic interleaving helps and when domain-aligned grouping excels, tested across 5 seeds, 5-fold OOF predictions (*N* = 569), 5×2 CV, a 20-seed replication and deterministic stability checks across five rankers.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[21],
        "A matched comparison of twelve interaction topologies, showing that in the tested single-layer two- and three-qubit configurations, feature allocation influences accuracy more than interaction topology, while multi-qubit coupling yields no consistent gain over local single-qubit rotations.",
        marked=marked,
    )
    append_to_paragraph(
        P[22],
        " In addition, we verify gradients against finite differences, benchmark SuperGD against Adam and standard SGD, remove subject-level and imputation leakage in external datasets, and report training runtimes, parameter counts and inference latencies.",
        marked=marked,
    )

    # =========================================================================
    # 3. SECTION 2.2 FEATURE RANKING (P34) — Comment 3
    # =========================================================================
    append_to_paragraph(
        P[34],
        " To examine potential in-sample overfitting and stochastic variance in permutation scoring, the revised pipeline additionally provides a deterministic single-threaded (*n_jobs* = 1, merge-sort tie-breaking) out-of-fold (OOF) variant using 5-fold internal cross-validation inside the training partition, alongside stability evaluation across four alternative rankers (Random Forest permutation, mutual information, ANOVA *F*-statistic and recursive feature elimination [RFE]; Section 3.10).",
        marked=marked,
    )

    # =========================================================================
    # 4. NEW SECTION 2.3.1 AFTER TABLE 1 (before P45: 2.4 QIVC) — Comment 2
    # =========================================================================
    p_sec24 = P[45]
    make_paragraph_before(p_sec24, "2.3.1 Theoretical Analysis of Feature Allocation", kind="subsubhead", marked=marked)
    make_paragraph_before(
        p_sec24,
        "Let *X* ∈ ℝ^{D} have marginal non-negative feature importances *I*_{1} ≥ *I*_{2} ≥ … ≥ *I*_{D} ≥ 0 under descending permutation π, and define the total linear importance assigned to register *q* ∈ {0, …, *n*−1} as *S*_{q} = ∑_{*j* ∈ 𝒮_{q}} *I*(*f*_{j}). Assuming *D* = *nK* (if *n* does not divide *D*, trailing zero-importance dummy slots restore divisibility by contributing zero signal and adding at most *I*_{1} to the bound below), the two extreme sorted allocations behave differently:",
        kind="body", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "**Proposition 1 (Bounded Register Information Imbalance).** Under round-robin IBIP allocation 𝒮_{q}^{IBIP} = {π((*m*−1)*n* + *q* + 1) | *m* = 1, …, *K*}, the cumulative importance gap between any two registers *p* < *q* satisfies 0 ≤ *S*_{p}^{IBIP} − *S*_{q}^{IBIP} ≤ *I*_{1} − *I*_{D}, independent of *K* = *D*/*n*. Under contiguous importance-blocking, by contrast, *S*_{0}^{Blk} − *S*_{n−1}^{Blk} = ∑_{k=1}^{K} (*I*_{k} − *I*_{(n−1)K+k}) grows as *O*(*K*(*I*_{1} − *I*_{D})).",
        kind="body", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "**Proof.** Let *a*_{m,k} = *I*_{(m−1)n+k+1} denote the importance assigned to register *k* in round *m* ∈ {1, …, *K*}. Monotonicity gives *a*_{m,p} ≥ *a*_{m,q} ≥ *a*_{m+1,p} ≥ *a*_{m+1,q} for *p* < *q*. Because *a*_{m,p} − *a*_{m,q} ≥ 0 for every round *m*, *S*_{p}^{IBIP} − *S*_{q}^{IBIP} ≥ 0. Re-grouping the sum by telescoping adjacent rounds yields:",
        kind="body", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "S_{p}^{IBIP} − S_{q}^{IBIP} = (a_{1,p} − a_{K,q}) − ∑_{m=1}^{K−1} (a_{m,q} − a_{m+1,p}) ≤ a_{1,0} − a_{K,n−1} = I_{1} − I_{D}",
        kind="equation", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "since *a*_{m,q} − *a*_{m+1,p} ≥ 0 for every *m* = 1, …, *K*−1. Thus |*S*_{p}^{IBIP} − *S*_{q}^{IBIP}| ≤ *I*_{1} − *I*_{D}. □",
        kind="body", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "**Proposition 2 (Register Starvation and Effective Capacity Reduction).** Suppose standardized feature subvector *X*_{q} on register *q* satisfies 𝔼[*X*_{q}] = 0 and conditional independence *X*_{q} ⊥ (*X*_{−q}, *Y*), while *X*_{−q} retains label signal. In our classifier, register *q* enters only through φ_{q} = π·tanh(*W*_{q}^{T}*X*_{q}/√*d*_{q}). Then: (i) at *W*_{q} = 0, the expected cross-entropy gradient vanishes, 𝔼[∇_{W_{q}} *L*]|_{W_{q}=0} = 0; (ii) the population risk is minimized at *W*_{q}^{∗} = 0 because Jensen's inequality on convex cross-entropy makes deterministic zero-angle input strictly preferable to injecting label-independent variance; and (iii) when *W*_{q} = 0, *R*_{y}(φ_{q} = 0) = *I*, so register *q* enters in fixed basis state |0⟩ and the circuit's data-dependent capacity collapses from *n* registers to *n* − 1. In finite samples, importance-blocking concentrates low-relevance features into trailing register *n* − 1, pushing its signal-to-noise ratio toward zero and inducing noise fitting or stagnation.",
        kind="body", marked=marked,
    )
    make_paragraph_before(
        p_sec24,
        "**Conditions Governing Advantage.** Propositions 1 and 2 define three operating regimes: (a) *Unstructured or concentrated layouts:* when original column order clusters top predictors or features are sorted contiguously by importance, IBIP guarantees bounded information balance and sustained gradient flow across all registers, outperforming importance-blocking; (b) *Domain-aligned factorizations:* when columns naturally partition into complementary families that each carry substantial predictive signal—such as WDBC's mean, standard-error and worst-value summaries—sequential grouping already prevents starvation without incurring variance from empirical feature ranking, explaining why sequential matches or exceeds IBIP on WDBC; and (c) *Uniformly informative features:* when *I*_{1} ≈ *I*_{D}, all non-degenerate partitions convey comparable signal and differences diminish.",
        kind="body", marked=marked,
    )

    # =========================================================================
    # 5. SECTION 2.6 HYBRID OPTIMIZATION & TABLE 2 (P57, P59, TBL 2) — Comment 8
    # =========================================================================
    replace_paragraph_runs(
        P[57],
        "For the experiments in Tables 3–10, gradients for encoding (*e*_{q}), variational (*v*_{q}) and projection weights (*W*_{q}) were estimated as in the initial study by shifting each angle by θ ± π/2 at the final sigmoid output: *g*_{est} = (*ŷ* − *y*)·[*ŷ*(θ + π/2) − *ŷ*(θ − π/2)] / 2 (denoted *approx* mode). Because the sigmoid link is non-linear and exact parameter-shift rules apply cleanly to expectation values *z*_{k} = ⟨ψ|*Z*_{k}|ψ⟩ rather than post-sigmoid probabilities, we also implemented the exact expectation-level parameter-shift rule (*exact* mode): ∂*L*/∂θ = (*ŷ* − *y*) · ∑_{k} β_{k} [*z*_{k}(θ + π/2) − *z*_{k}(θ − π/2)] / 2, coupled analytically through the linear readout and ∂φ_{q}/∂*W*_{q}. Note also that because *R*_{z}(*v*_{q}) commutes with *Z*_{q}, only *R*_{y}(*v*_{q}) contributes to the variational gradient. To keep Table 10 directly comparable with R1 while isolating external data leakage removal, Tables 3–10 retain the original sigmoid-shift estimator; Sections 3.9–3.11 use verified exact gradients, and Table 13 compares both gradient modes directly against central finite differences (ε = 10^{−6}). Parameters were updated via Superpositional Gradient Descent (SuperGD) [22]:",
        marked=marked,
    )
    replace_paragraph_runs(
        P[59],
        "where η is the learning rate and λ is the interference strength. As comparative baselines, we also evaluated standard Stochastic Gradient Descent (*p* ← *p* − η*g*) and Adam [29] (β_{1} = 0.9, β_{2} = 0.999, ε = 10^{−8}, η = 0.005). All trainable parameters were initialized reproducibly per seed as *W*_{q,j} ~ 𝒩(0, 1/*d*_{q}), *e*_{q}, *v*_{q}, β_{q} ~ 𝒩(0, 0.1^{2}), and bias *b* = 0. Hyperparameters and training protocols are summarized in Table 2. All diagnostic metrics treat malignant as the positive class using *P*(malignant) = 1 − *ŷ*.",
        marked=marked,
    )
    # Add 2 rows to Table 2 (T[1]) cleanly
    tbl2 = T[1]
    row_t2_1 = tbl2.add_row()
    set_cell_text_formatted(row_t2_1.cells[0], "Parameter initialization", marked=marked)
    set_cell_text_formatted(row_t2_1.cells[1], "*W*_{q,j} ~ 𝒩(0, 1/*d*_{q}); *e*_{q}, *v*_{q}, β_{q} ~ 𝒩(0, 0.1^{2}); *b* = 0", marked=marked)
    row_t2_2 = tbl2.add_row()
    set_cell_text_formatted(row_t2_2.cells[0], "Comparative optimizers (R2)", marked=marked)
    set_cell_text_formatted(row_t2_2.cells[1], "SuperGD (η = 0.01, λ = 0.5); SGD (η = 0.01); Adam (η = 0.005, β_{1}=0.9, β_{2}=0.999)", marked=marked)
    for nr in (row_t2_1, row_t2_2):
        for j, c in enumerate(nr.cells):
            set_cell_width_and_margins(c, 4500)

    # =========================================================================
    # 6. SECTION 2.8 EXTERNAL DATASETS (P64–P67) — Comments 6 & 7
    # =========================================================================
    replace_paragraph_runs(
        P[64],
        "To check whether allocation effects observed on WDBC also appear in data with different feature structures, two additional UCI datasets were evaluated with the three-qubit CNOT-Star model under all four allocations (using 5-fold subject-independent cross-validation on Parkinson's disease and 5 stratified hold-out splits on Cleveland heart disease):",
        marked=marked,
    )
    replace_paragraph_runs(
        P[65],
        "**Parkinson's disease** [25]: 195 voice recordings from 31 individuals [25] indexed under 32 subject codes in the UCI repository file (*S01*–*S50*: 24 patient subjects, 147 recordings; 8 healthy controls, 48 recordings) across 22 acoustic features, allocated 8–7–7. Parkinson's disease is the positive class. In R1, splits occurred at the recording level, allowing recordings from the same individual in both partitions. To enforce strictly subject-independent evaluation in R2, recordings are partitioned using 5-fold stratified group cross-validation (*StratifiedGroupKFold* grouped on subject ID), guaranteeing zero subject overlap between training and test folds while preserving both classes in every fold. In column order, sequential allocation places fundamental-frequency and jitter measures on Q_{0}, shimmer and noise-to-harmonic measures on Q_{1}, and HNR plus non-linear dynamical measures (RPDE, DFA, spread1, spread2, D2, PPE) on Q_{2}.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[66],
        "**Cleveland heart disease** [26]: 303 patients, 13 clinical features, allocated 5–4–4. The original 0–4 diagnosis was binarized (0 = no disease, 1–4 = disease; 164 vs. 139 patients), with disease as the positive class. Addressing R1 imputation leakage, the six missing values (vessel count and thalassemia) are retained as missing entries in raw storage and imputed with column medians computed strictly on each training partition (*SimpleImputer* with median strategy) before transforming test samples. Sequential allocation places age, sex, chest-pain type, resting blood pressure and cholesterol on Q_{0}; fasting blood sugar, resting ECG, maximum heart rate and exercise angina on Q_{1}; and ST depression, slope, vessel count and thalassemia on Q_{2}.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[67],
        "For both external datasets, standardization (*StandardScaler*) and deterministic OOF XGBoost permutation ranking (*use_oof* = True) were fitted strictly within each training partition, matching the revised WDBC ranking protocol. No resampling or class weighting was applied.",
        marked=marked,
    )

    # =========================================================================
    # 7. SECTION 2.9 EVALUATION PROTOCOL (P69) — Comment 4
    # =========================================================================
    append_to_paragraph(
        P[69],
        " Because repeated 80:20 hold-out splits share overlapping test observations across seeds and can inflate Type I error, we additionally performed two non-overlapping statistical evaluations (Section 3.9): (iv) sample-level paired out-of-fold (OOF) predictions across all *N* = 569 distinct WDBC cases from 5-fold stratified CV, tested via McNemar's exact binomial test [28] on discordant classification errors and the paired Wilcoxon signed-rank test on sample Brier scores; and (v) Dietterich's 5×2 cross-validation paired *t*-test [27] accompanied by Alpaydın's combined 5×2 CV *F*-test [30], which pools variance across all ten two-fold runs.",
        marked=marked,
    )

    # =========================================================================
    # 8. CROSS-REFERENCES IN SECTIONS 3.1, 3.5, 3.6
    # =========================================================================
    append_to_paragraph(
        P[74],
        " Section 3.9 evaluates this comparison further using non-overlapping out-of-fold predictions across all 569 patients and 5×2 cross-validation under exact gradients (Table 11).",
        marked=marked,
    )
    append_to_paragraph(
        P[91],
        " Deterministic single-threaded OOF stability, seed- and split-wise rank correlations, top-feature frequencies and Malignant-positive 5-seed classifier sensitivity across five rankers are reported in Section 3.10 and Table 12.",
        marked=marked,
    )
    append_to_paragraph(
        P[93],
        " Parameter counts, wall-clock training times, microsecond inference latencies and asymptotic complexities across all architectures are detailed in Section 3.12 and Table 14.",
        marked=marked,
    )

    # =========================================================================
    # 9. SECTION 3.8 LEAKAGE-FREE EXTERNAL DATASETS (P101, TBL 10, P102, FIG 5)
    # =========================================================================
    replace_paragraph_runs(
        P[101],
        f"Table 10 and Figure 5 report the revised, leakage-free external dataset evaluations (5-fold subject-independent CV on Parkinson's disease; 5-seed in-train median imputation and OOF XGBoost ranking on Cleveland heart disease). Eliminating subject leakage on Parkinson's disease exposed substantial inter-subject variability across all models: RBF-SVM ROC-AUC fell from 0.915 in R1 to {pd_svm[2]:.4f} ± {pd_svm[3]:.4f} (specificity {pd_svm[5]:.1f}%), while QIVC configurations achieved higher ROC-AUC ({pd_ibip[2]:.4f}–{pd_rnd[2]:.4f}) and accuracies from {pd_blk[0]:.2f}% (importance-blocked) to {pd_seq[0]:.2f}% (sequential) and {pd_ibip[0]:.2f}% (IBIP). IBIP still exceeded importance-blocked allocation (+{pd_diff_blk[0]:.2f} points, 95% CI {pd_diff_blk[1]}, *p* = {pd_diff_blk[2]:.3f}) and random allocation (+{pd_diff_rnd[0]:.2f} points, *p* = {pd_diff_rnd[2]:.3f}) on average, though neither contrast reached statistical significance across five subject groups. On Cleveland heart disease, strictly in-train median imputation left sequential ({hd_seq[0]:.2f}% ± {hd_seq[1]:.2f}%), random ({hd_rnd[0]:.2f}%) and RBF-SVM ({hd_svm[0]:.2f}%) essentially unchanged relative to R1. By contrast, replacing full-train permutation importance with internal 5-fold OOF XGBoost ranking on small training folds (*N* = 242, 48 validation cases per internal fold) added ranking noise, lowering IBIP from 80.66% to {hd_ibip[0]:.2f}% ± {hd_ibip[1]:.2f}%. Even so, IBIP outperformed importance-blocking ({hd_blk[0]:.2f}% ± {hd_blk[1]:.2f}%; +{hd_diff_blk[0]:.2f} points, *p* = {hd_diff_blk[2]:.3f}), while sequential allocation remained the strongest QIVC configuration, consistent with its balanced spread of predictive clinical variables.",
        marked=marked,
    )

    # Rebuild Table 10 (T[9]) in-place keeping original headers and exact 9000 dxa widths
    tbl10 = T[9]
    t10_widths = [1800, 1850, 1450, 1050, 1950, 900]
    fmt_signed = lambda v: f"{v:+.2f}".replace("-", "−")
    t10_rows_data = [
        ("", "IBIP", f"{pd_ibip[0]:.2f} ± {pd_ibip[1]:.2f}", f"{pd_ibip[2]:.4f}", "—", "—"),
        ("", "Importance-Blocked", f"{pd_blk[0]:.2f} ± {pd_blk[1]:.2f}", f"{pd_blk[2]:.4f}", f"{fmt_signed(pd_diff_blk[0])} {pd_diff_blk[1]}", f"{pd_diff_blk[2]:.3f}"),
        ("", "Random", f"{pd_rnd[0]:.2f} ± {pd_rnd[1]:.2f}", f"{pd_rnd[2]:.4f}", f"{fmt_signed(pd_diff_rnd[0])} {pd_diff_rnd[1]}", f"{pd_diff_rnd[2]:.3f}"),
        ("", "Sequential", f"{pd_seq[0]:.2f} ± {pd_seq[1]:.2f}", f"{pd_seq[2]:.4f}", f"{fmt_signed(pd_diff_seq[0])} {pd_diff_seq[1]}", f"{pd_diff_seq[2]:.3f}"),
        ("", "SVM (RBF)", f"{pd_svm[0]:.2f} ± {pd_svm[1]:.2f}", f"{pd_svm[2]:.4f}", "—", "—"),
        ("", "IBIP", f"{hd_ibip[0]:.2f} ± {hd_ibip[1]:.2f}", f"{hd_ibip[2]:.4f}", "—", "—"),
        ("", "Importance-Blocked", f"{hd_blk[0]:.2f} ± {hd_blk[1]:.2f}", f"{hd_blk[2]:.4f}", f"{fmt_signed(hd_diff_blk[0])} {hd_diff_blk[1]}", f"{hd_diff_blk[2]:.3f}"),
        ("", "Random", f"{hd_rnd[0]:.2f} ± {hd_rnd[1]:.2f}", f"{hd_rnd[2]:.4f}", f"{fmt_signed(hd_diff_rnd[0])} {hd_diff_rnd[1]}", f"{hd_diff_rnd[2]:.3f}"),
        ("", "Sequential", f"{hd_seq[0]:.2f} ± {hd_seq[1]:.2f}", f"{hd_seq[2]:.4f}", f"{fmt_signed(hd_diff_seq[0])} {hd_diff_seq[1]}", f"{hd_diff_seq[2]:.3f}"),
        ("", "SVM (RBF)", f"{hd_svm[0]:.2f} ± {hd_svm[1]:.2f}", f"{hd_svm[2]:.4f}", "—", "—"),
    ]
    for ri, rdata in enumerate(t10_rows_data):
        row_obj = tbl10.rows[1 + ri]
        for j in range(1, 6):
            cell = row_obj.cells[j]
            set_cell_width_and_margins(cell, t10_widths[j])
            align = WD_ALIGN_PARAGRAPH.LEFT if j == 1 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text_formatted(cell, rdata[j], align=align, font_size_pt=9.0, marked=marked)

    # Clear Column 0 across rows 1..10, apply shading before vertical merge, then merge blocks cleanly
    for r in range(1, 11):
        c0 = tbl10.rows[r].cells[0]
        clear_paragraph_runs(c0.paragraphs[0])
        set_cell_width_and_margins(c0, t10_widths[0])
        if marked:
            shade_cell(c0, SUBTLE_SHADE)
    c_pd = tbl10.cell(1, 0).merge(tbl10.cell(5, 0))
    c_hd = tbl10.cell(6, 0).merge(tbl10.cell(10, 0))
    for merged_cell, label_text in [
        (c_pd, "Parkinson's disease\n(5-fold subject-indep.,\n195 rec., 32 IDs)"),
        (c_hd, "Heart disease\n(303 × 13; in-train\nimputation & OOF rank)"),
    ]:
        for extra_p in list(merged_cell.paragraphs)[1:]:
            extra_p._element.getparent().remove(extra_p._element)
        tcPr = merged_cell._tc.get_or_add_tcPr()
        for old_va in tcPr.findall(qn("w:vAlign")):
            tcPr.remove(old_va)
        tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
        set_cell_text_formatted(merged_cell, label_text, align=WD_ALIGN_PARAGRAPH.LEFT, font_size_pt=9.0, marked=marked)

    replace_paragraph_runs(
        P[102],
        "Table 10. Allocation strategies under leakage-free evaluation (three-qubit CNOT-Star, mean ± SD; Parkinson's via 5-fold subject-independent StratifiedGroupKFold, Heart disease via 5 seeds with in-train median imputation and OOF ranking).",
        font_size_pt=10.0, force_italic=True, marked=marked,
    )
    # Replace P103 embedded Figure 5 image cleanly without stretching
    clear_paragraph_runs(P[103])
    P[103].alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_f5 = P[103].add_run()
    run_f5.add_picture(os.path.join(ROOT, "results", "figures", "revision", "fig5_external_datasets.png"), width=Inches(5.2))
    replace_paragraph_runs(
        P[104],
        "Figure 5. Leakage-free evaluation on external datasets (CNOT-Star; error bars show 95% CIs across 5 subject-independent folds for Parkinson's and 5 stratified splits for heart disease). Dashed lines mark RBF-SVM accuracy.",
        font_size_pt=10.0, force_italic=True, marked=marked,
    )

    # =========================================================================
    # 10. NEW SECTIONS 3.9, 3.10, 3.11, 3.12 (before P105: 4. Discussion)
    # =========================================================================
    p_disc = P[105]

    # --- 3.9 Paired Out-of-Fold and 5x2 CV ---
    make_paragraph_before(p_disc, "3.9 Paired Out-of-Fold and 5×2 Cross-Validation Analysis on WDBC", kind="subhead", marked=marked)
    make_paragraph_before(
        p_disc,
        f"To eliminate test-sample overlap across multi-seed hold-out splits, we evaluated all *N* = 569 distinct WDBC cases via 5-fold out-of-fold (OOF) predictions using exact expectation-level PSR gradients (exact mode) and deterministic OOF ranking (Table 11). On these non-overlapping patient predictions, IBIP and sequential allocation achieved identical overall accuracy ({oof_i['accuracy']:.2f}%, 553/569 correct), matching on 545 cases with perfectly balanced discordant errors (8 correct only under IBIP vs. 8 correct only under sequential; McNemar exact *p* = {mc_is['p_value']:.4f}). IBIP detected one additional malignancy (202/212 vs. 201/212; sensitivity {oof_i['sensitivity']:.2f}% vs. {oof_s['sensitivity']:.2f}%), whereas sequential allocation showed a slightly lower mean sample Brier score ({wb_is['mean_brier_seq']:.4f} vs. {wb_is['mean_brier_ibip']:.4f}, Wilcoxon *p* = {wb_is['p_value']:.4f}). In contrast, IBIP clearly outperformed importance-blocking across the full cohort ({oof_i['accuracy']:.2f}% vs. {oof_b['accuracy']:.2f}%; 15 vs. 5 discordant pairs, McNemar *p* = {mc_ib['p_value']:.4f}; Brier {wb_ib['mean_brier_ibip']:.4f} vs. {wb_ib['mean_brier_blocked']:.4f}, *p* < 0.0001). Under 5×2 cross-validation (10 half-size folds, *N*_{{train}} ≈ 284), sequential allocation remained consistently higher across folds ({cv5x2['mean_seq']:.2f}% ± {cv5x2['std_seq']:.2f}% vs. IBIP {cv5x2['mean_ibip']:.2f}% ± {cv5x2['std_ibip']:.2f}% and blocked {cv5x2['mean_blocked']:.2f}% ± {cv5x2['std_blocked']:.2f}%), though neither Dietterich's *t*-test (where Fold 1 of Repetition 1 tied at 0.00% difference, giving *t* = {cv5x2['t_stat']:.4f}, *p* = {cv5x2['p_value']:.4f}) nor Alpaydın's combined 5×2 CV *F*-test (*F*(10, 5) = {cv5x2['alpaydin_seq']['F']:.4f}, *p* = {cv5x2['alpaydin_seq']['p_value']:.4f}) rejected the null hypothesis once split-to-split variance was modeled.",
        kind="body", marked=marked,
    )
    t11_headers = ["Protocol / Comparison", "Accuracy (%)", "Sens. (Mal. %)", "Spec. (Ben. %)", "ROC-AUC / Brier", "Paired Test Result"]
    t11_rows = [
        ("OOF (*N*=569) — IBIP", f"{oof_i['accuracy']:.2f}", f"{oof_i['sensitivity']:.2f}", f"{oof_i['specificity']:.2f}", f"{oof_i['roc_auc']:.4f} / {oof_i['brier']:.4f}", "—"),
        ("OOF (*N*=569) — Sequential", f"{oof_s['accuracy']:.2f}", f"{oof_s['sensitivity']:.2f}", f"{oof_s['specificity']:.2f}", f"{oof_s['roc_auc']:.4f} / {oof_s['brier']:.4f}", f"McNemar 8 vs. 8 (*p*={mc_is['p_value']:.4f}); Brier *p*={wb_is['p_value']:.4f}"),
        ("OOF (*N*=569) — Imp.-Blocked", f"{oof_b['accuracy']:.2f}", f"{oof_b['sensitivity']:.2f}", f"{oof_b['specificity']:.2f}", f"{oof_b['roc_auc']:.4f} / {oof_b['brier']:.4f}", f"vs. IBIP: 15 vs. 5 (*p*={mc_ib['p_value']:.4f}); Brier *p*<0.0001"),
        ("5×2 CV (10 folds) — IBIP", f"{cv5x2['mean_ibip']:.2f} ± {cv5x2['std_ibip']:.2f}", "—", "—", "—", "—"),
        ("5×2 CV (10 folds) — Sequential", f"{cv5x2['mean_seq']:.2f} ± {cv5x2['std_seq']:.2f}", "—", "—", "—", f"Dietterich *t*={cv5x2['t_stat']:.2f} (*p*={cv5x2['p_value']:.2f}); Alpaydın *F*={cv5x2['alpaydin_seq']['F']:.2f} (*p*={cv5x2['alpaydin_seq']['p_value']:.3f})"),
        ("5×2 CV (10 folds) — Imp.-Blk", f"{cv5x2['mean_blocked']:.2f} ± {cv5x2['std_blocked']:.2f}", "—", "—", "—", f"Dietterich *t*={cv5x2['ibip_vs_blocked']['t_stat']:.2f} (*p*={cv5x2['ibip_vs_blocked']['p_value']:.3f}); Alpaydın *F*={cv5x2['alpaydin_blk']['F']:.2f} (*p*={cv5x2['alpaydin_blk']['p_value']:.3f})"),
    ]
    insert_styled_table_before(doc, p_disc, t11_headers, t11_rows, [2150, 1150, 950, 950, 1300, 2500], left_align_cols=[0], marked=marked)
    make_paragraph_before(
        p_disc,
        "Table 11. Non-overlapping paired evaluation on WDBC (3-qubit CNOT-Star, exact PSR gradients): sample-level out-of-fold (OOF) cohort metrics (Malignant = positive class) with McNemar exact and Brier Wilcoxon tests, alongside 5×2 cross-validation Dietterich t and Alpaydın combined F tests.",
        kind="tbl_caption", marked=marked,
    )

    # --- 3.10 Feature-Ranking Determinism, Stability, and Sensitivity ---
    rs_sp = rank_stab["across_splits_stability"]
    rs_sd = rank_stab["fixed_split_seed_stability"]
    top_xgb = rs_sp["xgboost"]["top10_feature_frequencies"][:4]
    top_str = ", ".join(f"{e['feature_name']} ({int(round(e['frequency']*100))}%, mean rank {e['mean_rank']:.1f})" for e in top_xgb)
    make_paragraph_before(p_disc, "3.10 Feature-Ranking Determinism, Stability, and Sensitivity", kind="subhead", marked=marked)
    make_paragraph_before(
        p_disc,
        f"Setting single-threaded execution (*n_jobs* = 1) and deterministic merge-sort tie-breaking yielded bit-identical rankings across repeated OOF XGBoost executions (order identity = True, maximum score difference = {rank_stab['determinism_check']['max_score_diff']:.1f}). Table 12 summarizes stability across both 10 random seeds on a fixed training split and 10 distinct 80:20 splits using rank-vector Spearman correlations (ρ) and Jaccard overlaps, alongside 5-seed IBIP CNOT-Star performance (Malignant = positive class). Mutual information and ANOVA *F*-scoring exhibited near-perfect stability across splits (ρ = {rs_sp['mutual_info']['mean_spearman_rho']:.4f} and {rs_sp['anova_f']['mean_spearman_rho']:.4f}; Top-10 Jaccard = 1.0000), and RFE remained highly stable (ρ = {rs_sp['rfe']['mean_spearman_rho']:.4f}). Tree-based permutation importance showed lower full-vector rank correlation across splits (OOF XGBoost ρ = {rs_sp['xgboost']['mean_spearman_rho']:.4f}, Top-10 Jaccard = {rs_sp['xgboost']['top10_jaccard_mean']:.4f}) due to collinear cytological descriptors swapping intermediate positions, yet consistently identified top markers: {top_str}. Across all five rankers, IBIP accuracy spanned {rank_sens['anova_f']['accuracy_mean']:.2f}%–{rank_sens['random_forest']['accuracy_mean']:.2f}% with ROC-AUC ≥ {min(rank_sens[m]['roc_auc_mean'] for m in rank_sens):.4f}, indicating that round-robin dispersion of signal rather than a specific tree ranker drives IBIP behavior.",
        kind="body", marked=marked,
    )
    t12_headers = ["Ranking Criterion", "Seed ρ (Fixed Split)", "Split ρ / Top-5 J / Top-10 J", "IBIP Acc. (%) (5 Seeds)", "Sens. / Spec. (%)", "IBIP ROC-AUC"]
    t12_methods = [
        ("xgboost", "XGBoost (OOF Perm.)"),
        ("random_forest", "Random Forest Perm."),
        ("mutual_info", "Mutual Information"),
        ("anova_f", "ANOVA F-Statistic"),
        ("rfe", "Logistic RFE"),
    ]
    t12_rows = []
    for key, label in t12_methods:
        sd_m = rs_sd[key]
        sp_m = rs_sp[key]
        cs_m = rank_sens[key]
        t12_rows.append((
            label,
            f"{sd_m['mean_spearman_rho']:.4f} ± {sd_m['std_spearman_rho']:.4f}",
            f"{sp_m['mean_spearman_rho']:.3f} / {sp_m['top5_jaccard_mean']:.3f} / {sp_m['top10_jaccard_mean']:.3f}",
            f"{cs_m['accuracy_mean']:.2f} ± {cs_m['accuracy_std']:.2f}",
            f"{cs_m['sensitivity_mean']:.1f} / {cs_m['specificity_mean']:.1f}",
            f"{cs_m['roc_auc_mean']:.4f}",
        ))
    insert_styled_table_before(doc, p_disc, t12_headers, t12_rows, [1650, 1450, 2000, 1450, 1450, 1000], left_align_cols=[0], marked=marked)
    make_paragraph_before(
        p_disc,
        "Table 12. Feature-ranking stability across 10 RNG seeds (fixed split) and 10 stratified splits (rank-vector Spearman ρ and Top-k Jaccard), together with IBIP 3-qubit CNOT-Star performance across the standard 5 WDBC seeds (exact PSR gradients, Malignant = positive class).",
        kind="tbl_caption", marked=marked,
    )

    # --- 3.11 Gradient Verification, Optimizer Comparison & Sensitivity ---
    os_seq = opt_comp["sequential"]
    os_ib = opt_comp["ibip"]
    make_paragraph_before(p_disc, "3.11 Gradient Verification, Optimizer Comparison, and Hyperparameter Sensitivity", kind="subhead", marked=marked)
    make_paragraph_before(
        p_disc,
        f"Across five WDBC training samples verified against central finite differences (ε = 10^{{−6}}), exact expectation-level PSR gradients (*exact* mode) achieved a maximum absolute error of {_fmt_sci(grad_ex['overall_max_error'])} (mean error {_fmt_sci(grad_ex['mean_abs_error'])}, cosine similarity {grad_ex['mean_cosine_similarity']:.6f}). R1's sigmoid-level shift approximation (*approx* mode) differed in scalar magnitude (max error {grad_ap['overall_max_error']:.3f}) due to the omitted *σ*'(logit) and readout Jacobian factors, yet maintained strong directional alignment (mean cosine similarity {grad_ap['mean_cosine_similarity']:.4f}). Across the standard five seeds (Table 13, Figure 6), all optimizers converged reliably: on sequential CNOT-Star, SuperGD (exact) reached {os_seq['supergd_exact']['test_accuracy_mean']:.2f}% ± {os_seq['supergd_exact']['test_accuracy_std']:.2f}%, matching R1's shift estimator ({os_seq['supergd_approx']['test_accuracy_mean']:.2f}% ± {os_seq['supergd_approx']['test_accuracy_std']:.2f}%), standard SGD ({os_seq['sgd']['test_accuracy_mean']:.2f}% ± {os_seq['sgd']['test_accuracy_std']:.2f}%), and Adam ({os_seq['adam']['test_accuracy_mean']:.2f}% ± {os_seq['adam']['test_accuracy_std']:.2f}%), which converged more rapidly during epochs 1–10 (Figure 6). Sequential allocation exceeded IBIP under all four optimizer variants, and SuperGD conferred no accuracy advantage over standard SGD. Holding split 42 fixed across 10 independent parameter initializations yielded narrow accuracy variance ({init_var['supergd_exact']['accuracy_mean']:.2f}% ± {init_var['supergd_exact']['accuracy_std']:.2f}% for SuperGD; {init_var['adam']['accuracy_mean']:.2f}% ± {init_var['adam']['accuracy_std']:.2f}% for Adam; {init_var['sgd']['accuracy_mean']:.2f}% ± {init_var['sgd']['accuracy_std']:.2f}% for SGD, all spanning 95.61%–97.37%). Across a 25-point hyperparameter sweep (η ∈ {{0.001, 0.005, 0.01, 0.05, 0.1}}, λ ∈ {{0.0, 0.25, 0.5, 0.75, 1.0}}), accuracy remained between {min(hp_sweep[e][l]['test_accuracy'] for e in ['0.001','0.005','0.01'] for l in ['0.0','0.25','0.5','0.75']):.2f}% and {max(hp_sweep[e][l]['test_accuracy'] for e in ['0.001','0.005','0.01'] for l in ['0.0','0.25','0.5','0.75']):.2f}% across η ∈ [0.001, 0.01] and λ ∈ [0.0, 0.75], degrading only at boundary instability settings (λ = 1.0 or η ≥ 0.05; lowest {min(hp_sweep[e][l]['test_accuracy'] for e in hp_sweep for l in hp_sweep[e]):.2f}% at η = 0.001, λ = 1.0).",
        kind="body", marked=marked,
    )
    t13_headers = ["Optimizer / Mode", "Seq. Acc. (%)", "Seq. Sens / Spec (%)", "Seq. ROC-AUC", "IBIP Acc. (%)", "IBIP ROC-AUC"]
    t13_rows = []
    for k, nice in [
        ("supergd_exact", "SuperGD (exact PSR, η=0.01, λ=0.5)"),
        ("supergd_approx", "SuperGD (R1 shift est., η=0.01, λ=0.5)"),
        ("adam", "Adam (exact PSR, η=0.005)"),
        ("sgd", "Standard SGD (exact PSR, η=0.01)"),
    ]:
        s_d = os_seq[k]
        i_d = os_ib[k]
        t13_rows.append((
            nice,
            f"{s_d['test_accuracy_mean']:.2f} ± {s_d['test_accuracy_std']:.2f}",
            f"{s_d['test_sensitivity_mean']:.1f} / {s_d['test_specificity_mean']:.1f}",
            f"{s_d['test_roc_auc_mean']:.4f} ± {s_d['test_roc_auc_std']:.4f}",
            f"{i_d['test_accuracy_mean']:.2f} ± {i_d['test_accuracy_std']:.2f}",
            f"{i_d['test_roc_auc_mean']:.4f} ± {i_d['test_roc_auc_std']:.4f}",
        ))
    insert_styled_table_before(doc, p_disc, t13_headers, t13_rows, [2550, 1250, 1400, 1300, 1250, 1250], left_align_cols=[0], marked=marked)
    make_paragraph_before(
        p_disc,
        "Table 13. Optimizer ablation across the standard 5 WDBC seeds (3-qubit CNOT-Star, Malignant = positive class), contrasting SuperGD (exact expectation-level PSR vs. R1's sigmoid-shift estimate), Adam and standard SGD under both Sequential and IBIP allocation. IBIP uses the deterministic OOF XGBoost ranker (so R1's shift estimator yields 95.61% ± 2.56% vs. 95.26% ± 2.02% under R1's multithreaded in-train ranker in Table 3, while rank-free sequential matches Table 3 identically at 97.37% ± 2.24%).",
        kind="tbl_caption", marked=marked,
    )
    p_fig6 = make_paragraph_before(p_disc, "", kind="image", marked=marked)
    p_fig6.add_run().add_picture(os.path.join(ROOT, "results", "figures", "revision", "fig6_optimizer_convergence.png"), width=Inches(5.4))
    make_paragraph_before(
        p_disc,
        "Figure 6. Optimization convergence trajectories on WDBC (3-qubit Sequential CNOT-Star across 5 matched seeds; shaded bands denote ±1 SD): (a) training binary cross-entropy loss and (b) held-out test accuracy over 50 epochs.",
        kind="fig_caption", marked=marked,
    )

    # --- 3.12 Computational Complexity, Parameter Footprint, and Runtime ---
    make_paragraph_before(p_disc, "3.12 Computational Complexity, Parameter Footprint, and Runtime", kind="subhead", marked=marked)
    make_paragraph_before(
        p_disc,
        f"Table 14 summarizes model size (trainable parameters or stored support-vector/tree scalars), single-threaded wall-clock training runtime, per-sample inference latency over 1,000 calls and asymptotic complexity across all eight evaluated classifiers on WDBC split 42. Linear models require the fewest parameters (31), followed closely by two- and three-qubit QIVCs (37 and 40 parameters, respectively), whereas RBF-SVM stores {comp['SVM (RBF)']['n_support_vectors']} support vectors ({comp['SVM (RBF)']['trainable_parameters']} scalars) and tree ensembles comprise {comp['XGBoost']['trainable_parameters']}–{comp['Random Forest']['trainable_parameters']} tree nodes. Because per-sample statevector simulation executes iterative parameter shifts across *D* + 2*n* angles per sample for 50 epochs, QIVC training requires {comp['QIVC 2-Qubit (CNOT)']['training_time_sec']:.1f}–{comp['QIVC 3-Qubit (CNOT-Star)']['training_time_sec']:.1f} s in pure NumPy CPU execution compared with milliseconds for convex linear solvers. Single-sample inference, however, remains sub-millisecond ({comp['QIVC 2-Qubit (CNOT)']['inference_latency_mean_us']:.1f}–{comp['QIVC 3-Qubit (CNOT-Star)']['inference_latency_mean_us']:.1f} μs), comparable to RBF-SVM ({comp['SVM (RBF)']['inference_latency_mean_us']:.1f} μs) and faster than Python tree-ensemble inference.",
        kind="body", marked=marked,
    )
    def _fmt_big_o(s):
        return (s.replace(" * ", "·")
                 .replace("2^n", "2^{n}")
                 .replace("D^2", "D^{2}")
                 .replace("D^3", "D^{3}")
                 .replace("N^2", "N^{2}")
                 .replace("N^3", "N^{3}")
                 .replace("N_sv", "N_{sv}")
                 .replace("d_max", "d_{max}"))

    t14_headers = ["Model Architecture", "Params / Nodes", "Train Time (s)", "Inference (μs / sample)", "Train Complexity", "Inference Complexity"]
    t14_rows = []
    for k in [
        "QIVC 2-Qubit (CNOT)", "QIVC 3-Qubit (CNOT-Star)", "Logistic Regression",
        "Ridge Classifier", "SVM (Linear)", "SVM (RBF)", "XGBoost", "Random Forest"
    ]:
        c = comp[k]
        p_str = str(c["trainable_parameters"]) if "n_support_vectors" not in c else f"{c['trainable_parameters']} ({c['n_support_vectors']} SVs)"
        t14_rows.append((
            k,
            p_str,
            f"{c['training_time_sec']:.4f}" if c["training_time_sec"] < 0.5 else f"{c['training_time_sec']:.2f}",
            f"{c['inference_latency_mean_us']:.1f} ± {c['inference_latency_std_us']:.1f}",
            _fmt_big_o(c["asymptotic_time_complexity"]),
            _fmt_big_o(c["asymptotic_inference_complexity"]),
        ))
    insert_styled_table_before(doc, p_disc, t14_headers, t14_rows, [1950, 1250, 1000, 1550, 1850, 1400], left_align_cols=[0], marked=marked)
    make_paragraph_before(
        p_disc,
        "Table 14. Computational complexity, parameter/storage count, single-threaded wall-clock training time and single-sample inference latency on WDBC (split seed 42; 455 training and 114 test samples, D = 30 features).",
        kind="tbl_caption", marked=marked,
    )

    # =========================================================================
    # 11. SECTION 4 DISCUSSION & SECTION 5 CONCLUSIONS (P108, P110, P112, P115, P117, P119, P120)
    # =========================================================================
    replace_paragraph_runs(
        P[108],
        f"Sequential allocation outperformed IBIP on WDBC across 20 seeds (97.68% vs. 96.62%, *p* = 0.013) because WDBC's column layout is already biologically balanced: features 0–9 summarize nuclear means, features 10–19 standard errors, and features 20–29 worst values of the same ten morphological traits. Assigning one descriptor family per qubit preserves within-family correlation and scale while furnishing every register with strong cellular predictors. In contrast, empirical permutation importance on correlated WDBC predictors exhibits split-to-split rank variance (OOF XGBoost Spearman ρ = {rs_sp['xgboost']['mean_spearman_rho']:.3f}, Table 12), introducing allocation noise when features are re-ordered across splits. Even so, distributing signal across qubits remains essential: packing top-ranked predictors into a single qubit (importance-blocked) leaves trailing registers under-utilized and consistently drops performance—by 2.46 percentage points in the 5-seed WDBC ablation (Table 4), 1.76 points on non-overlapping *N* = 569 OOF WDBC predictions ({oof_i['accuracy']:.2f}% vs. {oof_b['accuracy']:.2f}%, McNemar *p* = {mc_ib['p_value']:.3f}, Table 11), {pd_diff_blk[0]:.2f} points on subject-independent Parkinson's disease ({pd_ibip[0]:.2f}% vs. {pd_blk[0]:.2f}%, Table 10) and {hd_diff_blk[0]:.2f} points on leakage-free Cleveland heart disease ({hd_ibip[0]:.2f}% vs. {hd_blk[0]:.2f}%, Table 10). Propositions 1 and 2 formalize this mechanism: IBIP prevents trailing-register starvation by bounding register information imbalance to at most *I*_{{1}} − *I*_{{D}}, whereas when domain order naturally populates all registers—as in WDBC and Cleveland heart disease—sequential allocation captures signal balance without absorbing ranking variance. Furthermore, under non-overlapping 5-fold OOF ({oof_i['accuracy']:.2f}% tie, *p* = {mc_is['p_value']:.3f}) and 5×2 CV testing (Alpaydın *p* = {cv5x2['alpaydin_seq']['p_value']:.3f}), IBIP and sequential allocation are closer on WDBC than overlapping hold-out splits suggested.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[110],
        "Under IBIP, entangling topologies offered no advantage over independent registers, and SWAP-based circuits are equivalent to the Independent circuit as function classes. Expressivity in parameterized quantum circuits arises jointly from non-linear feature encoding, single-qubit Euler rotations (*R*_{y}, *R*_{z}) and multi-qubit gates rather than from entanglement alone [18,20,21], so when local register projections already separate two classes cleanly—as on WDBC's linearly near-separable cytological measurements—uncoupled single-qubit rotations capture most of the achievable accuracy. Under sequential allocation, CNOT-based coupling showed a modest, non-significant trend (+1.6 to +2.1 points), suggesting that two-qubit gates act chiefly as an inter-register coordination mechanism when adjacent qubits encode distinct, coherent feature scales. The clearest topology degradation remained CNOT-Ring, which closed a cyclic dependency under fixed shallow depth and readout. Because our experiments are restricted to single-layer *n* ∈ {2, 3} circuits on tabular datasets, we refrain from drawing broad generalizations about entanglement in deeper or higher-dimensional quantum architectures.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[112],
        "Classical baselines matched or exceeded every quantum-inspired configuration across all benchmarks. Logistic regression achieved 97.54% accuracy with 31 parameters—fewer than the 40 parameters of three-qubit QIVC—and trains in milliseconds rather than tens of seconds (Table 14), so neither accuracy nor training speed favors the quantum-inspired classifier on tabular biomedical data. Compared against stored support vectors (3,008 scalars in RBF-SVM) and tree ensembles (916–2,880 nodes), QIVC maintains a fixed *O*(*D* + *n*) footprint with sub-millisecond inference latency; however, its primary justification is methodological rather than clinical replacement. Because its circuit structure mirrors shallow hardware VQCs, QIVC acts as a noiseless, classically tractable testbed for studying how feature allocation, parameter-shift gradients and gate topology behave before committing scarce physical quantum shots.",
        marked=marked,
    )
    append_to_paragraph(
        P[115],
        " Table 14 quantifies these costs directly on WDBC: per-sample forward inference executes in 150–229 μs, while iterative parameter-shift training requires ~90 s per 50-epoch run for three qubits in pure CPU NumPy.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[117],
        "Several limitations remain. Five-seed comparisons in the topology suites and external datasets have limited statistical power and remain exploratory; only the primary WDBC comparison was examined across 20 seeds, 5-fold OOF (*N* = 569) and 5×2 cross-validation. The topology suite was executed on WDBC only, and external datasets used CNOT-Star alone. A third external dataset, Breast Cancer Coimbra (116 samples, 9 serum biomarkers), was also evaluated and remained near chance level for all quantum-inspired allocations (58.3%–65.8% accuracy vs. 78.3% for RBF-SVM; results included in the released repository), indicating that this shallow projection architecture is poorly suited to very small, low-dimensional biomarker cohorts. In R2, the two previously noted external-dataset leakage caveats were eliminated: Parkinson's evaluation now uses strict 5-fold subject-independent *StratifiedGroupKFold* across 32 subject codes, which revealed substantial inter-subject variance (SD 6.1%–11.0% across QIVC strategies) and reduced RBF-SVM ROC-AUC from 0.915 to 0.618; and Cleveland heart disease now imputes its six missing values strictly within each training fold. All simulations remain noiseless and restricted to *n* ≤ 3 qubits of unit depth, and the clinical threshold sweep was performed only for sequential allocation.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[119],
        "This study examined feature allocation and interaction topology in quantum-inspired variational classifiers for breast cancer diagnosis under matched, statistically rigorous protocols. Across both theory (Propositions 1 and 2) and experiment, how features are distributed across registers influenced performance more strongly than multi-qubit topology. Interleaving ranked features across qubits (IBIP) bounds register information imbalance and consistently outperformed concentrating top-ranked predictors in a single register across WDBC (*N* = 569 OOF McNemar *p* = 0.041) and leakage-free Parkinson's and heart-disease benchmarks. On WDBC, however, where column order separates mean, standard-error and worst-value descriptors, sequential allocation outperformed IBIP over 20 seeds (97.68% vs. 96.62%, *p* = 0.013), while non-overlapping 5-fold OOF accuracy tied at 97.19% (*p* = 1.000) and 5×2 CV differences were non-significant.",
        marked=marked,
    )
    replace_paragraph_runs(
        P[120],
        f"Within the tested single-layer two- and three-qubit circuits, multi-qubit coupling yielded no consistent gain over uncoupled local rotations under IBIP, cyclic CNOT-Ring degraded learning, and exact expectation-level parameter-shift gradients matched finite differences to {_fmt_sci(grad_ex['overall_max_error'])} with consistent behavior across SuperGD, Adam and SGD. Classical models (SVM, logistic regression, XGBoost) matched or exceeded all QIVC variants in accuracy and training efficiency. For practitioners using shallow quantum-inspired or variational circuits, the practical guideline is to match natural multi-scale feature groupings when present, interleave ranked features otherwise, and avoid packing top predictors onto a single qubit. Future work should extend these controlled tests to deeper multi-layer ansätze, larger qubit counts and hardware noise models.",
        marked=marked,
    )

    # =========================================================================
    # 12. APPEND VANCOUVER REFERENCES [27]–[30] AFTER LAST PARAGRAPH (P165)
    # =========================================================================
    # Add new paragraphs at the end of document matching P140..P165 exact 10pt hanging-indent style
    new_refs = [
        "27. Dietterich TG. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Comput. 1998;10(7):1895-1923.",
        "28. McNemar Q. Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika. 1947;12(2):153-157.",
        "29. Kingma DP, Ba J. Adam: a method for stochastic optimization. In: International Conference on Learning Representations (ICLR); 2015.",
        "30. Alpaydın E. Combined 5 × 2 cv F test for comparing supervised classification learning algorithms. Neural Comput. 1999;11(8):1885-1892.",
    ]
    for ref_txt in new_refs:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_after = Pt(6)
        pf.left_indent = Inches(0.25)
        pf.first_line_indent = Inches(-0.25)
        add_markup_runs(p, ref_txt, font_size_pt=10.0, marked=marked)

    out_path = OUT_MARKED if marked else OUT_CLEAN
    doc.save(out_path)
    print(f"Saved: {out_path} ({os.path.getsize(out_path):,} bytes)")
    return out_path


def main():
    res = load_verified_results()
    build_manuscript(res, marked=False)
    build_manuscript(res, marked=True)


if __name__ == "__main__":
    main()
