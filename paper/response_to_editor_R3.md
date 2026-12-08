Dear Dr. Kuang,

Thank you for your careful reading of the revised manuscript and for recommending minor revision. We address the four points below. No new experiments were run; all changes are textual, and in the accompanying marked copy only the changes made in this round are highlighted in yellow.

1. “Please ensure that all numerical and statistical results in the response letters agree with the final manuscript. In particular, the response to Reviewer 3 reports 97.68% versus 96.62% (p = 0.013), while the final 20-seed analysis reports 97.41% versus 97.19% (p = 0.601) for sequential versus IBIP.”\
The figures 97.68% versus 96.62% (p = 0.013) were the 20-seed results of the first revision, which used an in-sample, multithreaded feature ranking and approximate gradients. They were superseded when every experiment was regenerated with the corrected pipeline (out-of-fold, deterministic ranking and exact parameter-shift gradients), which gives 97.41% versus 97.19% (p = 0.601). The final values are the only ones valid for the current manuscript. To remove any ambiguity, Section 3.1 now quotes the earlier figures explicitly and explains why they changed. We also checked every number in the current response letters against the final manuscript; the earlier result appears in them only where it is explicitly labelled as the previous result.

2. “Please retain the appropriately cautious interpretation of IBIP and avoid implying general superiority beyond what the revised results support.”\
We have kept this interpretation throughout and tightened three remaining phrases. In the Abstract, IBIP with uncoupled qubits is now described as “nominally” the most accurate allocation, with its unadjusted p-value. In Sections 3.2 and 3.4, the corresponding statements now say “numerically” the most accurate or highest. The manuscript states that IBIP is not a universally preferable allocation, that it did not differ significantly from sequential allocation with the primary circuit, and that its demonstrable benefit is limited to avoiding the concentration of the top-ranked features on one qubit (Abstract; Sections 3.1, 4.1 and 5).

3. “Please clarify that Proposition 3 is a theoretical sufficient/limiting condition rather than evidence that the empirical datasets satisfy the stated independence assumptions.”\
A clarifying statement has been added directly after Proposition 3 (Section 2.6): Proposition 3 is a theoretical limiting condition, not a claim that the datasets studied satisfy its independence assumptions; real feature blocks are correlated with other features and with the label, so Section 3.2 measures their informativeness directly. The following paragraph now refers to “the limiting failure mode of Proposition 3 and its partial forms”, and Section 3.2 now says that WDBC is far from the limiting case of Proposition 3, rather than that the scenario of the proposition “does not arise”.

4. “Please conduct a final consistency check of numerical values and all table, figure, and section references.”\
We carried out a complete check. All nine tables and six figures are cited in the text, in numerical order, and every section reference points to an existing section. All 33 references are cited. The numerical values in the Abstract, Results, Discussion and Conclusions were checked against the tables and the stored results, and the section and page references in the response letters were checked against the final layout. The manuscript remains within 20 pages; to keep it so after the additions, Figures 1, 3, 4, 5 and 6 were reduced slightly in size, without any change to their content.

We thank you again for your helpful comments.

Sincerely,\
Daksh Kaila, on behalf of all authors
