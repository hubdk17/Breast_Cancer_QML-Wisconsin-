# -*- coding: utf-8 -*-
# R2 manuscript content. Every number is read from results/r2/summary.json (r2_analyze.py).
# Markup: **bold**, *italic*, ^sup^, ~sub~
import json
import numpy as np

S = json.load(open('/home/claude/breast_cancer_qml-wisconsin-/results/r2/summary.json'))
X = json.load(open('/home/claude/breast_cancer_qml-wisconsin-/results/r2/extras.json'))
T3, T4, T7, T8, T9, T10, T11, T12 = (S['table3'], S['table4'], S['table7'], S['table8'], S['table9'], S['table10'],
                                     S['table11'], S['table12'])
T5, T6 = S['T5_two_qubit'], S['T6_three_qubit']
OOF = S['oof']
BS = S['block_signal']
REP0 = sorted(OOF)[0]


def f2(v): return f"{v:.2f}"
def f4(v): return f"{v:.4f}"
def sg(v, nd=2):
    v = 0.0 if abs(v) < 0.5 * 10 ** (-nd) else v
    return (f"+{v:.{nd}f}" if v > 0 else f"−{abs(v):.{nd}f}" if v < 0 else f"{0:.{nd}f}")
def pv(p): return "*p* < 0.001" if p < 0.001 else f"*p* = {p:.3f}"
def pvt(p): return "< 0.001" if p < 0.001 else f"{p:.3f}"
def pm(m, s): return f"{m:.2f} ± {s:.2f}"
def ci(d): return f"[{sg(d['ci_lo'])}, {sg(d['ci_hi'])}]"


A5, A20, ACV = T3['5 seeds (hold-out)'], T3['20 seeds (hold-out)'], T3['5 × 5-fold CV']
a20 = A20['accuracy']
acv = ACV['accuracy']
o0 = OOF[REP0]
nrep_mc = len(OOF)
mc_p = [OOF[r]['mcnemar_ibip_vs_sequential']['p'] for r in OOF]
mcb_p = [OOF[r]['mcnemar_ibip_vs_importance_blocked']['p'] for r in OOF]
blk20 = T4['importance_blocked']['vs_ibip_20']
blkcv = T4['importance_blocked']['vs_ibip_cv']
rnd20 = T4['random']['vs_ibip_20']
rndcv = T4['random']['vs_ibip_cv']
seqcv = T4['sequential']['vs_ibip_cv']

TITLE = ("Importance-Balanced Interleaved Feature Projection for Quantum-Inspired Variational Classifiers: A Controlled Study of Feature Allocation and Interaction Topology in Breast Cancer Diagnosis")
KEYWORDS = ("Quantum-Inspired Machine Learning; Variational Quantum Classifier; Feature Allocation; Circuit Topology; Breast Cancer Diagnosis; Statistical Validation")

B = []
def H1(t): B.append(("h1", t))
def H2(t): B.append(("h2", t))
def P(t): B.append(("p", t))
def L(*items): B.append(("list", items))
def EQ(t): B.append(("eq", t))
def FIG(f, w_in, cap): B.append(("fig", (f, w_in, cap)))
def TAB(rows, widths, cap, left_cols=1): B.append(("tab", (rows, widths, cap, left_cols)))
SB = []
def STAB(rows, widths, cap, left_cols=1): SB.append(("tab", (rows, widths, cap, left_cols)))
def SFIG(f, w_in, cap): SB.append(("fig", (f, w_in, cap)))

exec(open('/home/claude/build/r2/body_r2.py', encoding='utf8').read())
