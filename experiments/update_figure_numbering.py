import re

def update_figures():
    with open('paper/manuscript_clean_submission.md', 'r', encoding='utf-8') as f:
        text = f.read()

    # 1. Add Figure 2 after Section 2.4.4
    fig2_block = """
The structural distinction between contiguous block allocation and the proposed IBIP round-robin cyclic allocation is illustrated schematically in Figure 2.

```
                 Figure 2: Importance-Balanced Interleaved Projection (IBIP) Scheme
   Contiguous Allocation (Register Starvation) vs. Proposed Round-Robin IBIP (Strictly Bounded Information Imbalance)
                 [See results/figures/revision/fig2_ibip_illustration.png for 300 DPI render]
```
"""
    # Insert before Section 2.5
    target_sec25 = "### 2.5 Hybrid Quantum-Inspired Variational Classifier Architecture"
    if fig2_block.strip() not in text:
        text = text.replace(target_sec25, fig2_block + "\n" + target_sec25)
        print("[OK] Inserted Figure 2 before Section 2.5")

    # 2. Add Figure 1 after Section 2.5.3 (before Section 2.6)
    fig1_block = """
The overall end-to-end classification workflow—from data ingestion and in-train feature ranking to IBIP cyclic projection, statevector simulation, and linear readout—is summarized in Figure 1.

```
                 Figure 1: End-to-End Quantum-Inspired Variational Classification Workflow
   Data Ingestion -> Stratified Partition -> XGBoost Ranking (Train-only) -> IBIP Allocation -> Hybrid QIVC Circuit -> Readout
                 [See results/figures/revision/fig1_workflow.png for 300 DPI render]
```
"""
    target_sec26 = "### 2.6 Circuit Interaction Topologies"
    if fig1_block.strip() not in text:
        text = text.replace(target_sec26, fig1_block + "\n" + target_sec26)
        print("[OK] Inserted Figure 1 before Section 2.6")

    # 3. Add Figure 4 in Section 3.2
    fig4_block = """
The comparative classification accuracies across all seven interaction graphs under IBIP and Sequential allocation are plotted in Figure 4.

```
                 Figure 4: Three-Qubit Interaction Topologies under IBIP and Sequential Allocation on WDBC
         Test Accuracy Across 7 Interaction Graphs Comparing IBIP vs. Sequential Allocation (95% CI Error Bars)
                 [See results/figures/revision/fig4_three_qubit_topologies.png for 300 DPI render]
```
"""
    target_sec33 = "### 3.3 Controlled Ablation: IBIP vs. Sequential Partitioning on WDBC"
    if fig4_block.strip() not in text:
        text = text.replace(target_sec33, fig4_block + "\n" + target_sec33)
        print("[OK] Inserted Figure 4 before Section 3.3")

    # 4. Rename old Figure 8 to Figure 5
    old_fig8 = """```
                 Figure 8: Four-Way Ablation Analysis on WDBC
        Mean Test Accuracy across 5 Matched Seeds with Paired Differences
   [See results/figures/figure8_4way_ablation.png for publication-quality render]
```"""
    new_fig5 = """```
                 Figure 5: Four-Way Feature Allocation Ablation Study on WDBC
        Mean Test Accuracy Across 5 Matched Seeds: Sequential, Random, Importance-Blocked, and IBIP
   [See results/figures/revision/fig3_allocation_ablation.png for 300 DPI render]
```"""
    if old_fig8 in text:
        text = text.replace(old_fig8, new_fig5)
        print("[OK] Renamed Figure 8 to Figure 5")

    # 5. Remove Figure 10 placeholder and update text from (Table 10 and Figure 10) to (Table 10)
    text = text.replace("(Table 10 and Figure 10)", "(Table 10)")
    old_fig10 = """```
       Figure 10: Quantitative Topology Analysis on WDBC (Star vs. Chain)
   Subsystem Von Neumann Entanglement Entropy and Gradient Norm Dynamics
 [See results/figures/figure10_topology_quantitative_analysis.png for 300 DPI render]
```"""
    if old_fig10 in text:
        text = text.replace(old_fig10, "")
        print("[OK] Removed redundant Figure 10 block")

    # 6. Rename Figure 11 to Figure 8
    old_fig11 = """```
                 Figure 11: Optimizer Convergence Trajectories on WDBC
     (a) Training Loss Trajectory and (b) Validation Accuracy Trajectory Over 50 Epochs
  [See results/figures/revision/figure_optimizer_convergence.png for publication-quality render]
```"""
    new_fig8 = """```
                 Figure 8: Optimization Dynamics and Empirical Gradient Convergence on WDBC
     (a) Training Loss Trajectory and (b) Validation Accuracy Trajectory Over 50 Epochs
  [See results/figures/revision/figure_optimizer_convergence.png for 300 DPI render]
```"""
    if old_fig11 in text:
        text = text.replace(old_fig11, new_fig8)
        text = text.replace("Table 15 and Figure 11", "Table 15 and Figure 8")
        print("[OK] Renamed Figure 11 to Figure 8")

    # Save updated manuscript
    with open('paper/manuscript_clean_submission.md', 'w', encoding='utf-8') as f:
        f.write(text)
    print("Successfully updated paper/manuscript_clean_submission.md")

    # Update response_to_reviewers_R2.md
    with open('paper/response_to_reviewers_R2.md', 'r', encoding='utf-8') as f:
        resp = f.read()
    if 'Figure 11' in resp:
        resp = resp.replace('Figure 11', 'Figure 8')
        with open('paper/response_to_reviewers_R2.md', 'w', encoding='utf-8') as f:
            f.write(resp)
        print("[OK] Updated Figure 11 -> Figure 8 in response_to_reviewers_R2.md")

if __name__ == '__main__':
    update_figures()
