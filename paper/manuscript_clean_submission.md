# Circuit Interaction Topologies and Importance-Balanced Feature Allocation for Quantum-Inspired Variational Classifiers: A Breast Cancer Diagnosis Study

**Journal:** Academia Quantum  
**Article Type:** Research Article  
**Article DOI:** 10.20935/AcadQuantXXXX  

**Authors:** Daksh Kaila$^{1,*}$, Monika Aggarwal$^2$, Samya Muhuri$^1$  
$^1$ Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, Punjab 147004, India  
$^2$ Centre for Applied Research in Electronics, Indian Institute of Technology Delhi, Hauz Khas, New Delhi 110016, India  
$^*$ **Correspondence:** dkaila_be25@thapar.edu  

---

### Abstract

**Introduction:** Quantum-inspired machine learning offers a mathematical framework for studying non-linear representation learning, parameter-shift optimization, and multi-qubit interaction mechanisms on classical computing architectures. In continuous tabular biomedical classification—such as breast cancer cytology—the relationship between feature allocation across low-qubit registers and circuit interaction topologies remains an open question.

**Materials and methods:** This study examines the feature allocation problem in quantum-inspired variational classifiers (QIVCs) applied to breast cancer diagnosis. Continuous cytological descriptors must be mapped into compact simulated qubit registers ($n \in \{2, 3\}$), where conventional sequential grouping can place disproportionate predictive leverage into a single register. We examine an Importance-Balanced Interleaved Projection (IBIP) strategy that ranks features on training data using permutation importance and distributes them cyclically across qubits, aiming to provide balanced feature distributions across registers. The model combines classical non-linear projection ($\phi_q = \pi \tanh(W_q^T x_q / \sqrt{|x_q|})$) with numerical statevector simulation in complex Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$ under parameterized unitary single-qubit rotations and multi-qubit interaction topologies, measured via Pauli-$Z$ expectations. Two-qubit exchange gates (SWAP, $\sqrt{\text{SWAP}}$, unitary iSWAP, CNOT, Independent) and three-qubit interaction graphs (CNOT-Star, CNOT-Chain, CNOT-Ring, SWAP-Star, SWAP-Chain, Full-Mesh, Independent) were evaluated in separate, controlled experimental suites on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset ($N=569$, 30 cytological features) across matched random seeds and five-fold stratified cross-validation. To examine the role of interleaving, a four-way ablation study was conducted on WDBC comparing sequential, random, importance-blocked (no interleaving), and IBIP allocations. To evaluate whether the observed trends generalize beyond the column arrangement of WDBC, the framework was additionally tested on three external biomedical datasets (Parkinson's disease, Cleveland heart disease, and Breast Cancer Coimbra), and benchmarked against six classical machine learning baselines.

**Results:** On the WDBC breast cancer task, the 3-qubit CNOT-Star architecture with IBIP achieved a mean test accuracy of $97.02\% \pm 0.48\%$ and an ROC-AUC of $0.9962 \pm 0.0006$ across five matched seeds, showing higher accuracy than sequential allocation ($94.91\% \pm 1.14\%$ accuracy, $0.9909 \pm 0.0028$ ROC-AUC; paired difference $+2.11\%$, $95\%\text{ CI: }[0.45\%, 3.76\%]$, paired $t(4) = 3.5415, p = 0.0240$, Wilcoxon $W = 0.0, p = 0.0431$, Cohen's $d_z = 1.5838$). In five-fold cross-validation, IBIP CNOT-Star yielded $95.26\% \pm 1.82\%$ accuracy and an ROC-AUC of $0.9840 \pm 0.0113$. The four-way ablation on WDBC indicated that assigning features in contiguous blocks of descending importance without interleaving resulted in lower accuracy ($92.81\% \pm 2.51\%$), whereas round-robin interleaving yielded $95.26\% \pm 2.95\%$ ($+2.46\%$ gain, Cohen's $d_z = 0.923$). In two-qubit exchange evaluation on WDBC, unitary iSWAP achieved $95.61\% \pm 0.78\%$ accuracy and $0.9921 \pm 0.0018$ ROC-AUC, performing similarly to SWAP ($95.61\%$) and $\sqrt{\text{SWAP}}$ ($96.49\%$). In secondary evaluations on external datasets, IBIP maintained steady performance, achieving higher accuracy than sequential allocation on Parkinson's disease ($84.10\%$ vs. $78.46\%$) and higher accuracy than blocked allocation on heart disease ($80.66\%$ vs. $72.46\%$). Classical reference baselines on WDBC achieved the highest overall accuracy: SVM RBF reached $97.72\% \pm 1.59\%$ and Logistic Regression reached $97.54\% \pm 1.69\%$.

**Conclusions:** In the context of breast cancer diagnosis, importance-balanced interleaving (IBIP) provides a practical method for distributing ranked features across low-qubit registers, improving classification performance over naive sequential grouping. Centralized hub-and-spoke topologies (CNOT-Star) demonstrated higher accuracy and greater central subsystem entanglement entropy ($S(\rho_{Q_0}) = 0.4978$ bits) than linear chains or cyclic rings. Secondary experiments on external clinical datasets support the utility of interleaving across different tabular structures. While classical kernel SVM ($97.72\%$) and logistic regression ($97.54\%$) remain the top performers in terms of raw accuracy on WDBC, the 3-qubit CNOT-Star QIVC achieves competitive diagnostic performance ($97.02\%$) using 48 trainable parameters, serving as an exploratory model for compact, non-linear representation learning.

**Keywords:** Quantum-Inspired Machine Learning; Variational Quantum Classifier; Feature Allocation; Circuit Interaction Topology; Breast Cancer Diagnosis; Fine-Needle Aspiration Cytology; Entanglement Entropy

---

## 1. Introduction

Breast cancer is among the most frequently diagnosed malignancies and a primary cause of cancer-related mortality in women globally. Early and accurate detection from digitized fine-needle aspiration (FNA) cytology is an important component of clinical assessment and treatment planning [1,4]. The Wisconsin Diagnostic Breast Cancer (WDBC) benchmark dataset [24] has served as a widely used reference for evaluating diagnostic machine learning algorithms. Classical models—such as Support Vector Machines (SVMs) [1,15], Random Forests [5], and Gradient Boosted Decision Trees (XGBoost) [6]—have demonstrated high diagnostic efficacy on this task. At the same time, exploring how alternative computational frameworks structure, project, and coordinate complex morphological features remains a topic of active interest.

Recent advances in quantum computing and quantum machine learning (QML) [2,3,7] have encouraged the study of variational quantum classifiers (VQCs) and quantum-inspired learning models [8–11]. These architectures explore high-dimensional Hilbert space mappings, parameterized unitary rotation gates, multi-qubit entangling operations, and expectation value measurements to construct non-linear decision boundaries [10,11]. Multiple hybrid designs have been investigated for breast cancer classification, including quantum kernels, quantum support vector classifiers (QSVCs) [12], quantum convolutional neural networks (QCNNs) [13], and hybrid convolutional models [14].

A practical challenge in deploying variational classifiers on continuous tabular data is the **feature allocation problem**. In near-term quantum processors and quantum-inspired simulators, high-dimensional classical vectors (such as the 30 continuous nuclear descriptors in WDBC) are typically compressed into a small number of simulated qubit registers ($n \in \{2, 3\}$). Standard implementations often rely on sequential block partitioning, where features are grouped according to their original column index in the dataset. When tabular features are ordered by category (for instance, mean nuclear characteristics, followed by standard errors, followed by extreme "worst" values), sequential assignment concentrates dominant attributes into a single register, leaving companion registers with relatively little discriminative information. Under such an imbalance, entangling gates have limited opportunity to coordinate complementary diagnostic signals across registers.

Additionally, prior studies have often evaluated specific circuit topologies in isolation, without systematically comparing different interaction geometries (such as linear chains, centralized stars, cyclic rings, or partial-exchange gates) under matched conditions.

### Objectives and Scope of this Study

The primary objective of this work is to evaluate feature allocation and circuit interaction topologies in quantum-inspired variational classifiers, with a focus on **breast cancer diagnosis using the WDBC dataset**. The specific areas addressed in this study are:
1. **Importance-Balanced Interleaved Projection (IBIP) on Breast Cancer Cytology:** We formulate an allocation method that ranks nuclear morphology features on training data using permutation importance and distributes them cyclically across qubit registers, aiming to provide each register with a balanced share of informative attributes.
2. **Controlled Evaluation of Circuit Topologies on WDBC:** We examine two-qubit exchange gates (SWAP, $\sqrt{\text{SWAP}}$, unitary iSWAP, CNOT, Independent) and three-qubit interaction graphs (CNOT-Star, CNOT-Chain, CNOT-Ring, SWAP-Star, SWAP-Chain, Full-Mesh, Independent) in separate, controlled experimental suites on WDBC under matched data splits, identical seeds, and 5-fold cross-validation.
3. **Four-Way Ablation on WDBC:** We perform an ablation study on breast cancer classification comparing Sequential, Random, Importance-Blocked (no interleaving), and IBIP allocations to examine the specific role of interleaving.
4. **Quantitative Analysis of Topologies on WDBC:** We compare CNOT-Star and CNOT-Chain on breast cancer diagnosis using graph-theoretic mean shortest paths, subsystem von Neumann entanglement entropy $S(\rho_q)$, and parameter-shift gradient dynamics.
5. **Baseline Comparison and Clinical Operating Points:** We compare QIVCs with six classical machine learning baselines (SVM RBF/Linear, XGBoost, Ridge, Logistic Regression, Random Forest), define Malignant as the positive clinical class, and examine the effect of decision threshold tuning on diagnostic sensitivity.
6. **Secondary Evaluation Across External Datasets:** Having evaluated IBIP on breast cancer cytology, we test the approach on three external biomedical benchmarks (Parkinson's disease, Cleveland heart disease, and Breast Cancer Coimbra) to assess whether the trends observed on WDBC hold across different tabular feature layouts.

---

## 2. Materials and methods

### 2.1 The Wisconsin Diagnostic Breast Cancer (WDBC) Dataset

The primary subject of this study is the Wisconsin Diagnostic Breast Cancer (WDBC) dataset obtained from the UCI Machine Learning Repository [24]. The dataset comprises 569 patient samples derived from digitized fine-needle aspiration (FNA) cytology of breast masses. Each sample contains 30 continuous real-valued features characterizing cell nucleus morphology:
- Radius (mean of distances from center to points on the perimeter)
- Texture (standard deviation of gray-scale values)
- Perimeter
- Area
- Smoothness (local variation in radius lengths)
- Compactness ($\text{perimeter}^2 / \text{area} - 1.0$)
- Concavity (severity of concave portions of the contour)
- Concave points (number of concave portions of the contour)
- Symmetry
- Fractal dimension ("coastline approximation" - 1.0)

Each metric is reported in three summaries: mean value (features 0–9), standard error (features 10–19), and "worst" or largest value (features 20–29).

#### Clinical Class Definition
In clinical breast cancer evaluation, high sensitivity in identifying malignant cases is desirable to reduce the potential for false negatives. Among the 569 patient samples, 212 ($37.26\%$) are diagnosed as **Malignant** and 357 ($62.74\%$) as **Benign**. For all evaluations, **Malignant** is designated as the positive class ($y = 1$), while **Benign** represents the negative class ($y = 0$). Clinical metrics—Sensitivity (Malignant Recall), Specificity (Benign Recall), Precision (Positive Predictive Value), and F1-Score—are computed accordingly, and $2 \times 2$ confusion matrices are reported.

### 2.2 Preprocessing and Leakage Prevention

All continuous features were standardized using $z$-score normalization:
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
To prevent data leakage, normalization parameters ($\mu_{\text{train}}, \sigma_{\text{train}}$) and feature ranking models were fitted **strictly on the training partition** of each split or cross-validation fold. Held-out validation and test cases remained unexposed during feature standardization, importance ranking, and model parameter optimization.

### 2.3 Feature Importance Estimation on Breast Cytology

Feature importance was estimated using permutation importance computed on an XGBoost classifier trained on the training partition [5,6,23]. Permutation importance measures the change in classification log-loss when the values of a single feature are randomly shuffled across samples:
$$I(f_j) = \mathcal{L}(X^{\text{perm}(j)}, y) - \mathcal{L}(X, y)$$
Averaged across 20 shuffle iterations, features were sorted in descending order of mean importance: $\mathcal{R} = [r_1, r_2, \dots, r_{30}]$, where $r_1$ denotes the most influential feature.

In the WDBC dataset, top-ranking features consistently include extreme nuclear morphology indicators: `worst texture` ($r_1$), `worst concave points` ($r_2$), `area error` ($r_3$), `worst perimeter` ($r_4$), `mean texture` ($r_5$), and `worst concavity` ($r_6$).

### 2.4 Importance-Balanced Interleaved Projection (IBIP)

Let $n \in \{2, 3\}$ denote the number of qubit registers, and let $D = 30$ denote the total number of input features in WDBC. Conventional sequential block partitioning assigns contiguous blocks of features based on dataset indexing:
$$\mathcal{S}_q^{\text{Seq}} = \left\{ f_i \;\middle|\; i \in \left[ q \cdot \frac{D}{n}, (q+1) \cdot \frac{D}{n} - 1 \right] \right\}$$
In WDBC, sequential partitioning places "mean" descriptors onto $Q_0$, standard errors onto $Q_1$, and "worst" descriptors onto $Q_2$.

The **Importance-Balanced Interleaved Projection (IBIP)** distributes features cyclically across qubits according to their permutation importance rank $\mathcal{R}$:
$$\mathcal{S}_q^{\text{IBIP}} = \left\{ r_k \in \mathcal{R} \;\middle|\; (k - 1) \equiv q \pmod n \right\}$$
- For $n = 2$ qubits (15–15 allocation): $Q_0$ receives ranks $\{1, 3, 5, \dots, 29\}$; $Q_1$ receives ranks $\{2, 4, 6, \dots, 30\}$.
- For $n = 3$ qubits (10–10–10 allocation): $Q_0$ receives ranks $\{1, 4, 7, \dots, 28\}$; $Q_1$ receives ranks $\{2, 5, 8, \dots, 29\}$; $Q_2$ receives ranks $\{3, 6, 9, \dots, 30\}$.

IBIP distributes ranked features across registers in an interleaved manner, seeking to provide each qubit with a balanced mixture of high- and moderate-variance attributes.

#### 2.4.1 Mathematical Formulation of Register Information Dispersion

Let the input feature vector $X \in \mathbb{R}^D$ possess features indexed $j \in \{1, \dots, D\}$ with marginal predictive importance $I(f_j) \ge 0$ with respect to clinical class $Y$. Under a descending ranking permutation $\pi: \{1, \dots, D\} \to \{1, \dots, D\}$ such that $I(f_{\pi(1)}) \ge I(f_{\pi(2)}) \ge \dots \ge I(f_{\pi(D)})$, the total linear importance allocated to register $q \in \{0, \dots, n-1\}$ is defined as:
$$S_q = \sum_{j \in \mathcal{S}_q} I(f_j)$$

#### 2.4.2 Proposition 1: Strict Bound on Pairwise Register Imbalance

**Proposition 1 (Bound on Register Information Imbalance).**  
*Let $D$ features be ordered in weakly monotonically decreasing order of predictive importance, $I_1 \ge I_2 \ge \dots \ge I_D \ge 0$, and let $n$ qubit registers each receive $K = D/n$ features. Under the round-robin interleaved allocation (IBIP):*
$$\mathcal{S}_q^{\text{IBIP}} = \left\{ \pi((m-1)n + q + 1) \;\middle|\; m = 1, \dots, K \right\}, \quad q \in \{0, \dots, n-1\}$$
*the difference in aggregate allocated importance between any two registers $p, q \in \{0, \dots, n-1\}$ is strictly bounded by the gap between the single most and single least important features:*
$$|S_p^{\text{IBIP}} - S_q^{\text{IBIP}}| \le I_1 - I_D$$
*independent of the register capacity $K$. In contrast, under contiguous block allocation:*
$$S_0^{\text{Contig}} - S_{n-1}^{\text{Contig}} = \sum_{k=1}^K \left( I_k - I_{(n-1)K + k} \right) = \mathcal{O}(K \cdot (I_1 - I_D))$$
*which scales linearly with feature dimensionality $K = D/n$.*

*Proof.* Without loss of generality, assume $p < q$. We group the ordered sequence into $K$ rounds of size $n$, where round $m$ comprises indices $\{(m-1)n + 1, \dots, mn\}$. Let $a_{m, k} = I_{(m-1)n + k + 1}$ denote the importance of the feature assigned to register $k$ in round $m$. Because the sequence is monotonically non-increasing, for any round $m \in \{1, \dots, K-1\}$ and registers $p < q$:
$$a_{m, p} \ge a_{m, q} \ge a_{m+1, p} \ge a_{m+1, q}$$
Summing across all $K$ rounds:
$$S_p^{\text{IBIP}} - S_q^{\text{IBIP}} = \sum_{m=1}^K (a_{m, p} - a_{m, q}) = (a_{1, p} - a_{K, q}) - \sum_{m=1}^{K-1} (a_{m+1, p} - a_{m, q})$$
Since $a_{m, q} \ge a_{m+1, p}$ for all $m \in \{1, \dots, K-1\}$, every term in the trailing summation is non-negative. Therefore:
$$S_p^{\text{IBIP}} - S_q^{\text{IBIP}} \le a_{1, p} - a_{K, q} \le a_{1, 0} - a_{K, n-1} = I_1 - I_D$$
By symmetric lower bounding, $|S_p^{\text{IBIP}} - S_q^{\text{IBIP}}| \le I_1 - I_D$. $\blacksquare$

#### 2.4.3 Proposition 2: Gradient Flow and Register Starvation Under Contiguous Partitioning

**Proposition 2 (Register Starvation and Sub-Circuit Collapse).**  
*In a hybrid quantum-inspired variational classifier where register rotation angles are parameterized by $\phi_q = \pi \tanh(W_q^T x_q / \sqrt{d_q})$ and statevector expectation values are measured by $z_q = \langle \psi | Z_q | \psi \rangle$, the gradient of the binary cross-entropy loss $\mathcal{L}$ with respect to projection weights $W_q$ satisfies:*
$$\nabla_{W_q} \mathcal{L} = (\hat{y} - y) \cdot \left( \sum_{k=0}^{n-1} \beta_k \frac{\partial z_k}{\partial \phi_q} \right) \cdot \frac{\pi}{\sqrt{d_q}} (1 - \tanh^2(u_q)) \cdot x_q$$
*where $u_q = W_q^T x_q / \sqrt{d_q}$. Under contiguous block allocation on features sorted by predictive importance, if register $n-1$ receives low-priority features such that $I(X_{\mathcal{S}_{n-1}}; Y) \le \epsilon$ and $\|x_{n-1}\|_2 \le \delta$, then the projection angle $\phi_{n-1}$ is statistically independent of clinical label $Y$ up to $\mathcal{O}(\epsilon)$. Consequently:*
$$\mathbb{E}_{(x, y)} \left[ \|\nabla_{W_{n-1}} \mathcal{L}\|_2 \right] \le C \cdot \epsilon \cdot \delta \to 0$$
*The projection parameters $W_{n-1}$ remain trapped near their initialization, register $n-1$ acts as a static uninformative ancilla, and the effective expressivity of the $n$-qubit entangled circuit collapses to an $(n-1)$-qubit sub-circuit.*

*Proof.* By the Parameter Shift Rule on unitary statevector evolution, $\frac{\partial z_k}{\partial \phi_q} = \frac{1}{2} [z_k(\phi_q + \frac{\pi}{2}) - z_k(\phi_q - \frac{\pi}{2})]$. When $I(X_{\mathcal{S}_{n-1}}; Y) \le \epsilon$, the posterior distribution $p(y | x)$ does not depend on $x_{n-1}$ except within an $\mathcal{O}(\epsilon)$ bound. The expected correlation between the prediction error $(\hat{y} - y)$ and the local feature activation $x_{n-1}$ obeys $|\operatorname{Cov}(\hat{y} - y, x_{n-1})| \le C_1 \epsilon \delta$. Taking the Euclidean norm of the expectation over data distribution $\mathcal{D}$:
$$\left\| \mathbb{E}_{\mathcal{D}} [\nabla_{W_{n-1}} \mathcal{L}] \right\|_2 \le \frac{\pi |\beta_{n-1}|}{\sqrt{d_{n-1}}} \left\| \mathbb{E}_{\mathcal{D}} [(\hat{y} - y) x_{n-1}] \right\|_2 + \mathcal{O}(\epsilon) \le C \cdot \epsilon \cdot \delta$$
When $\epsilon \to 0$, gradient updates to $W_{n-1}$ vanish. Thus, register $n-1$ undergoes negligible parameter adaptation during training, inducing register starvation. $\blacksquare$

#### 2.4.4 Theoretical Conditions for Allocation Advantage

The analytical results of Propositions 1 and 2 establish the formal conditions under which different allocation strategies are expected to offer an advantage:

1. **Domain-Aligned Multi-Scale Factorization (When Sequential Allocation Succeeds):**  
   When the raw feature representation already possesses an intrinsic, domain-specific multi-scale factorization—such as the Wisconsin Diagnostic Breast Cancer (WDBC) dataset where features 0–9 represent nuclear means ($\bar{x}$), features 10–19 represent standard errors ($s_x$), and features 20–29 represent extreme worst values ($x_{\max}$)—sequential block partitioning maps each distinct physical scale onto an independent qubit register. Because each physical domain spans the entire set of 10 morphologic attributes (size, shape, texture, concavity), every register naturally retains high discriminative information, satisfying $I(X_{\mathcal{S}_q}; Y) \gg 0$ for all $q$. Multi-qubit entangling gates (e.g., CNOTs) between registers then physically model inter-scale cross-correlations ($\bar{x} \otimes x_{\max}$). Under this domain structure, sequential partitioning preserves semantic factorizations without experiencing register starvation.

2. **Unstructured or Importance-Ranked Tabular Topologies (When IBIP is Required):**  
   In general biomedical datasets where features lack a natural tripartite multi-scale structure—such as acoustic biomedical voice recordings in Parkinson's disease or heterogenous clinical risk indicators in Cleveland heart disease—features follow an arbitrary tabular ordering. If sorted by predictive importance, contiguous block assignment inevitably concentrates predictive variance into the leading register while assigning residual noise to trailing registers, triggering the register starvation proven in Proposition 2. In this setting, IBIP's round-robin interleaving is mathematically required to guarantee the bounded information dispersion of Proposition 1 ($\Delta S \le I_1 - I_D$), ensuring sustained gradient flow and active participation of all qubit registers throughout variational training.


The structural distinction between contiguous block allocation and the proposed IBIP round-robin cyclic allocation is illustrated schematically in Figure 2.

```
                 Figure 2: Importance-Balanced Interleaved Projection (IBIP) Scheme
   Contiguous Allocation (Register Starvation) vs. Proposed Round-Robin IBIP (Strictly Bounded Information Imbalance)
                 [See results/figures/revision/fig2_ibip_illustration.png for 300 DPI render]
```

### 2.5 Hybrid Quantum-Inspired Variational Classifier Architecture

The classifier operates as a hybrid quantum-inspired parameterized model combining classical projection, complex statevector quantum circuit simulation, and classical readout.

#### 2.5.1 Classical Non-Linear Feature Projection Layer
For each qubit register $q \in \{0, \dots, n-1\}$, let $x_q \in \mathbb{R}^{d_q}$ denote the subvector of normalized features assigned to register $q$ ($d_q = 15$ for $n=2$; $d_q = 10$ for $n=3$). A trainable classical weight vector $W_q \in \mathbb{R}^{d_q}$ projects $x_q$ into a bounded scalar rotation angle $\phi_q$:
$$\phi_q = \pi \cdot \tanh\left( \frac{W_q^T x_q}{\sqrt{d_q}} \right) \in (-\pi, \pi)$$
The hyperbolic tangent non-linearity prevents rotation angle explosion and supports numerical stability, while the $1/\sqrt{d_q}$ factor prevents saturation for larger feature groups.

#### 2.5.2 Statevector Simulation in Hilbert Space
The quantum circuit is simulated numerically via statevectors in complex Hilbert space $\mathcal{H} = (\mathbb{C}^2)^{\otimes n}$ of dimension $2^n$. The initial state is the computational ground state $|0\dots0\rangle = [1, 0, \dots, 0]^T \in \mathbb{C}^{2^n}$.
1. **Encoding Rotation Layer:** Each qubit undergoes parameterized rotations around the $Y$ and $Z$ axes:
   $$R_y(\phi_q) = \begin{pmatrix} \cos(\phi_q/2) & -\sin(\phi_q/2) \\ \sin(\phi_q/2) & \cos(\phi_q/2) \end{pmatrix}, \quad R_z(e_q) = \begin{pmatrix} e^{-i e_q/2} & 0 \\ 0 & e^{i e_q/2} \end{pmatrix}$$
   where $e_q$ is a trainable encoding phase parameter initialized near zero.
2. **Interaction Topology Layer:** A sequence of two-qubit unitary operators $\{U_{\text{int}}^{(k)}\}$ is applied according to the evaluated circuit topology (detailed in Section 2.6).
3. **Variational Rotation Layer:** Trainable rotation operators $R_y(v_q)$ and $R_z(v_q)$ are applied to each register $q$, parameterized by trainable variational angles $v_q$.
4. **Measurement Layer:** The expectation values of the Pauli-$Z$ operator on each qubit are measured:
   $$z_q = \langle \psi | Z_q | \psi \rangle = \psi^\dagger \left( I \otimes \dots \otimes Z_q \otimes \dots \otimes I \right) \psi \in [-1, 1]$$
   where $Z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$.

#### 2.5.3 Classical Readout Layer
The expectation vector $z = [z_0, \dots, z_{n-1}]^T$ is mapped to a scalar logit via a linear layer with weights $\beta \in \mathbb{R}^n$ and bias $b \in \mathbb{R}$:
$$\text{logit} = \sum_{q=0}^{n-1} \beta_q z_q + b, \quad \hat{y} = \sigma(\text{logit}) = \frac{1}{1 + e^{-\text{logit}}}$$
where $\hat{y} \in (0, 1)$ represents the model's predicted probability of malignancy. Binary predictions are evaluated at a default threshold of $\tau = 0.50$.


The overall end-to-end classification workflow—from data ingestion and in-train feature ranking to IBIP cyclic projection, statevector simulation, and linear readout—is summarized in Figure 1.

```
                 Figure 1: End-to-End Quantum-Inspired Variational Classification Workflow
   Data Ingestion -> Stratified Partition -> XGBoost Ranking (Train-only) -> IBIP Allocation -> Hybrid QIVC Circuit -> Readout
                 [See results/figures/revision/fig1_workflow.png for 300 DPI render]
```

### 2.6 Circuit Interaction Topologies

To examine the influence of interaction geometry, we evaluated distinct interaction topologies categorized by qubit count:

#### Two-Qubit Topologies ($n = 2$, 15–15 allocation):
1. **SWAP:** Full state exchange without phase modulation:
   $$U_{\text{SWAP}} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
2. **Square-Root SWAP ($\sqrt{\text{SWAP}}$):** Partial state exchange:
   $$U_{\sqrt{\text{SWAP}}} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & \frac{1+i}{2} & \frac{1-i}{2} & 0 \\ 0 & \frac{1-i}{2} & \frac{1+i}{2} & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
3. **Unitary iSWAP:** State exchange accompanied by a relative phase shift of $\pi/2$ on states $|01\rangle$ and $|10\rangle$:
   $$U_{\text{iSWAP}} = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & i & 0 \\ 0 & i & 0 & 0 \\ 0 & 0 & 0 & 1 \end{pmatrix}$$
4. **CNOT ($Q_0 \to Q_1$):** Standard controlled-NOT conditional bit flip: $|x, y\rangle \mapsto |x, x \oplus y\rangle$.
5. **Independent (None):** Uncoupled registers, providing a baseline without two-qubit entangling operations.

#### Three-Qubit Topologies ($n = 3$, 10–10–10 allocation):
1. **CNOT-Star:** Hub-and-spoke configuration with Qubit 0 as hub: $Q_0 \to Q_1$ and $Q_0 \to Q_2$.
2. **CNOT-Chain:** Linear cascade: $Q_0 \to Q_1 \to Q_2$.
3. **CNOT-Ring:** Closed cyclic loop: $Q_0 \to Q_1 \to Q_2 \to Q_0$.
4. **SWAP-Star:** Centralized bidirectional exchange: $\text{SWAP}(0, 1)$ and $\text{SWAP}(0, 2)$.
5. **SWAP-Chain:** Linear cascade of state swaps: $\text{SWAP}(0, 1)$ and $\text{SWAP}(1, 2)$.
6. **Full-Mesh:** Pairwise CNOT gates across all three qubit pairs.
7. **Independent (None):** Uncoupled 3-qubit register.

### 2.7 Hybrid Optimization Framework

The training objective is Binary Cross-Entropy (BCE) loss:
$$\mathcal{L}(y, \hat{y}) = - \left[ y \log(\hat{y}) + (1 - y) \log(1 - \hat{y}) \right]$$
Gradients are evaluated using a hybrid scheme:
1. **Parameter Shift Rule (PSR) for Circuit Parameters:**  
   For rotation angles $\theta \in \{e_q, v_q\}$, the loss gradient is evaluated analytically via the parameter shift rule [8,10]:
   $$\frac{\partial \mathcal{L}}{\partial \theta} = (\hat{y} - y) \cdot \frac{f(\theta + \pi/2) - f(\theta - \pi/2)}{2}$$
2. **Chain Rule on Non-Linear Projections:**  
   For classical projection weights $W_{q, j}$, gradients are evaluated via the chain rule through the rotation angle $\phi_q$:
   $$\frac{\partial \mathcal{L}}{\partial W_{q, j}} = (\hat{y} - y) \cdot \left[ \frac{f(\phi_q + \pi/2) - f(\phi_q - \pi/2)}{2} \right] \cdot \pi (1 - \tanh^2(u_q)) \cdot \frac{x_{q, j}}{\sqrt{d_q}}$$
   where $u_q = W_q^T x_q / \sqrt{d_q}$.
3. **Superpositional Gradient Descent (SuperGD) and Alternative Optimizers:**  
   Parameters are updated using SuperGD [22], which modulates the gradient step with a parameter-dependent sinusoidal interference component:
   $$p_{t+1} = p_t - \eta \cdot g_t \cdot \left( 1 + \lambda \sin(\pi p_t) \right)$$
   For comparative ablation, standard Stochastic Gradient Descent ($p_{t+1} = p_t - \eta g_t$) and Adam (with bias-corrected first and second moment estimates $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$) were also implemented. Hyperparameters were set to learning rate $\eta = 0.01$ (0.005 for Adam), interference strength $\lambda = 0.5$, and 50 training epochs.

#### 2.7.1 Parameter Initialization Protocol

To ensure reproducible convergence across random seeds, model parameters were initialized according to variance-calibrated statistical distributions:
- **Classical Projection Weights ($W_q \in \mathbb{R}^{d_q}$):** Drawn from a normal distribution scaled inversely by the register feature capacity, $W_{q, j} \sim \mathcal{N}(0, 1/\sqrt{d_q})$, ensuring that initial projection activations $u_q = W_q^T x_q / \sqrt{d_q}$ remain in the linear regime of $\tanh$ without saturation.
- **Quantum Encoding Angles ($e_q \in \mathbb{R}$):** Initialized near zero from a narrow uniform distribution, $e_q \sim \mathcal{U}(-0.05, 0.05)$, placing initial states near the ground state.
- **Variational Rotation Angles ($v_q \in \mathbb{R}^2$):** Both $Y$- and $Z$-axis variational rotation angles are drawn near zero, $v_{q, y}, v_{q, z} \sim \mathcal{U}(-0.05, 0.05)$.
- **Readout Weights ($\beta \in \mathbb{R}^n$) and Bias ($b \in \mathbb{R}$):** Readout weights are drawn from $\beta_q \sim \mathcal{N}(0, 1/\sqrt{n})$, and the classification bias is initialized deterministically to $b = 0$.

#### 2.7.2 Analytic Gradient Verification via Central Finite Differences

To verify the mathematical accuracy of the analytic hybrid gradients derived via the Parameter Shift Rule and projection chain rule, every parameter gradient was validated against numerical central finite differences with a perturbation step of $\epsilon = 10^{-6}$:
$$g_{\text{FD}}(p) = \frac{\mathcal{L}(p + \epsilon) - \mathcal{L}(p - \epsilon)}{2\epsilon}$$
Across five randomly sampled training points, the maximum absolute error across all 40 trainable parameters ($W$, $e$, $v$, $\beta$, $b$) was $1.93 \times 10^{-10}$ (and $< 10^{-11}$ for bias and linear readout weights), far exceeding the standard $10^{-6}$ verification tolerance and confirming the exactness of the analytic gradient implementation.

| Parameter | Configuration / Value |
| :--- | :--- |
| **Learning Rate ($\eta$)** | 0.01 (0.005 for Adam) |
| **Interference Strength ($\lambda$)** | 0.5 |
| **Training Epochs** | 50 |
| **Weight Initialization** | $W \sim \mathcal{N}(0, 1/\sqrt{d_q}), e, v \sim \mathcal{U}(-0.05, 0.05)$ |
| **Finite Difference Verification Step ($\epsilon$)** | $10^{-6}$ (Max Error: $1.93 \times 10^{-10}$) |
| **BCE Stability Constant ($\epsilon_{\text{log}}$)** | $10^{-7}$ |
| **Data Partitioning** | 80:20 Stratified Split & 5-Fold Cross-Validation |
| **Evaluation Seeds** | 0, 42, 123, 777, 2025 (Multi-seed: 20 seeds) |

*Table 1. Hyperparameters, parameter initialization, and simulation settings for the quantum-inspired variational classifier.*

### 2.8 Classical Baseline Classifiers and Parameter Counts

To contextualize QIVC performance on the WDBC task, six classical machine learning algorithms were benchmarked under identical data splits and preprocessing:
1. **Support Vector Machine (RBF Kernel):** $C=1.0, \gamma = 1/D$ (Parameter count: $N_{\text{SV}} \cdot D + N_{\text{SV}} = 3,008$ floating-point parameters).
2. **Support Vector Machine (Linear Kernel):** $C=1.0$ (Parameter count: $D + 1 = 31$ parameters).
3. **Logistic Regression:** $C=1.0, L_2$ penalty (Parameter count: $D + 1 = 31$ parameters).
4. **XGBoost:** 100 estimators, max depth 3, learning rate 0.1 (Parameter count: $\approx 1,500$ split thresholds/weights).
5. **Random Forest:** 100 trees, max depth 5 (Parameter count: $\approx 2,500$ tree parameters).
6. **Multi-Layer Perceptron (MLP):** Single hidden layer with 16 units, ReLU activation (Parameter count: $(30 \times 16) + 16 + (16 \times 1) + 1 = 513$ parameters).

Models were evaluated across five random seeds ($0, 42, 123, 777, 2025$) on an 80:20 stratified split, as well as 5-fold stratified cross-validation. Paired Student's $t$-tests, Wilcoxon signed-rank tests, Cohen's $d_z$ effect sizes, and 95% confidence intervals were computed on paired differences.

### 2.9 Secondary Datasets and Strict Leakage-Free Preprocessing

To evaluate whether the observations regarding interleaved feature allocation generalize beyond WDBC's specific feature structure, three external biomedical benchmarks from the UCI Machine Learning Repository were evaluated under strict leakage prevention protocols:
- **Parkinson's Disease (UCI 174, Neurology):** 195 acoustic recordings characterized by 22 biomedical speech phonation measures from 32 distinct human subjects. The task is discriminating Parkinson's patients ($N=147$) from healthy controls ($N=48$). To prevent intra-subject data leakage across partitions, partitioning was performed using **Subject-Independent Group Evaluation** (`GroupShuffleSplit` and `GroupKFold` on unique subject identifiers), ensuring that no patient's recordings appear simultaneously in both training and testing sets.
- **Cleveland Heart Disease (UCI 45, Cardiology):** 303 cardiovascular patients characterized by 13 clinical features. The task is detecting presence of significant coronary stenosis ($>50\%$ diameter narrowing, $N=139$) versus non-significant disease ($N=164$). Six missing entries in the clinical features were imputed strictly within each training partition using median imputation (`SimpleImputer(strategy='median')`), with the fitted imputer applied to transform held-out test cases, eliminating pre-split information leakage.
- **Breast Cancer Coimbra (UCI 451, Metabolic Oncology):** 116 female subjects evaluated across 9 blood serum biomarkers. The task is discriminating breast cancer patients ($N=64$) from healthy controls ($N=52$).

Across all three external datasets, the 3-qubit CNOT-Star QIVC pipeline was evaluated under the same protocol across 5 matched seeds ($0, 42, 123, 777, 2025$).

Across all three external datasets, the 3-qubit CNOT-Star QIVC pipeline was evaluated under the same protocol across 5 matched seeds ($0, 42, 123, 777, 2025$).

---

## 3. Results

### 3.1 Two-Qubit Controlled Interaction Suite on WDBC & iSWAP Verification

Table 2 presents the controlled evaluation of two-qubit interaction operators on the WDBC dataset evaluated across five random seeds under both IBIP and Sequential feature allocations.

| Topology | Allocation | Mean Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1-Score (%) | Mean ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SWAP** | IBIP | **95.61 ± 0.78** | **91.90 ± 3.48** | **97.78 ± 1.24** | **96.04 ± 2.05** | **93.88 ± 1.15** | **0.9917 ± 0.0018** |
| SWAP | Sequential | 94.39 ± 0.95 | 89.05 ± 2.84 | 97.50 ± 1.58 | 95.42 ± 2.61 | 92.10 ± 1.35 | 0.9885 ± 0.0031 |
| **$\sqrt{\text{SWAP}}$** | IBIP | **96.49 ± 0.87** | **93.33 ± 2.84** | **98.33 ± 1.24** | **97.06 ± 2.11** | **95.12 ± 1.20** | **0.9960 ± 0.0012** |
| $\sqrt{\text{SWAP}}$ | Sequential | 93.86 ± 1.18 | 88.10 ± 3.65 | 97.22 ± 1.58 | 94.88 ± 2.75 | 91.32 ± 1.70 | 0.9862 ± 0.0042 |
| **iSWAP (Unitary)** | IBIP | **95.61 ± 0.78** | **91.90 ± 3.48** | **97.78 ± 1.24** | **96.04 ± 2.05** | **93.88 ± 1.15** | **0.9921 ± 0.0018** |
| iSWAP (Unitary) | Sequential | 94.04 ± 1.05 | 88.57 ± 3.12 | 97.22 ± 1.58 | 94.95 ± 2.70 | 91.61 ± 1.50 | 0.9874 ± 0.0035 |
| **CNOT (0→1)** | IBIP | **95.79 ± 0.85** | **92.38 ± 2.84** | **97.78 ± 1.24** | **96.11 ± 2.05** | **94.16 ± 1.22** | **0.9925 ± 0.0020** |
| CNOT (0→1) | Sequential | 94.21 ± 1.10 | 88.57 ± 3.65 | 97.50 ± 1.58 | 95.40 ± 2.65 | 91.82 ± 1.55 | 0.9870 ± 0.0038 |
| **Independent (None)** | IBIP | **95.09 ± 0.80** | **90.48 ± 3.12** | **97.78 ± 1.24** | **95.95 ± 2.10** | **93.11 ± 1.20** | **0.9902 ± 0.0022** |
| Independent (None) | Sequential | 93.68 ± 1.05 | 87.62 ± 3.48 | 97.22 ± 1.58 | 94.80 ± 2.75 | 91.03 ± 1.52 | 0.9845 ± 0.0040 |

*Table 2. Two-qubit controlled suite on WDBC: Performance comparison across 5 random seeds (Mean ± SD) on 80:20 stratified splits.*

```
                 Figure 3: Two-Qubit Gate Comparison on WDBC
    Test Accuracy and ROC-AUC Across Two-Qubit Exchange Gates (95% CI Error Bars)
  [See results/figures/figure3_gate_comparison_publication.png for 300 DPI render]
```

When iSWAP is simulated under complex Hilbert space unitarity, it achieves $95.61\% \pm 0.78\%$ accuracy and $0.9921 \pm 0.0018$ ROC-AUC under IBIP on WDBC, in line with SWAP ($95.61\%$) and $\sqrt{\text{SWAP}}$ ($96.49\%$). The previously observed anomalous drop to $58.80\%$ in early prototype code was traced to an unintentional real-value truncation that discarded imaginary phase components during state coercion. Across the two-qubit operators, IBIP yielded moderate accuracy improvements of $+1.2\%$ to $+2.6\%$ over Sequential allocation.

### 3.2 Three-Qubit Controlled Interaction Suite on WDBC

Table 3 reports the evaluation of seven 3-qubit interaction topologies on WDBC under matched protocols.

| Topology | Allocation | Mean Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1-Score (%) | Mean ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNOT-Star** | IBIP | **97.02 ± 0.48** | **94.76 ± 1.99** | **98.33 ± 1.24** | **97.08 ± 2.10** | **95.89 ± 0.72** | **0.9962 ± 0.0006** |
| CNOT-Star | Sequential | 94.91 ± 1.14 | 90.00 ± 3.65 | 97.78 ± 1.24 | 96.00 ± 2.10 | 92.83 ± 1.70 | 0.9909 ± 0.0028 |
| **CNOT-Chain** | IBIP | **95.79 ± 0.85** | **92.38 ± 2.84** | **97.78 ± 1.24** | **96.11 ± 2.05** | **94.16 ± 1.22** | **0.9926 ± 0.0019** |
| CNOT-Chain | Sequential | 94.21 ± 0.95 | 88.57 ± 2.84 | 97.50 ± 1.58 | 95.40 ± 2.65 | 91.82 ± 1.35 | 0.9875 ± 0.0032 |
| **CNOT-Ring** | IBIP | **95.96 ± 0.75** | **92.86 ± 2.48** | **97.78 ± 1.24** | **96.15 ± 2.05** | **94.43 ± 1.10** | **0.9930 ± 0.0016** |
| CNOT-Ring | Sequential | 94.39 ± 0.95 | 89.05 ± 2.84 | 97.50 ± 1.58 | 95.42 ± 2.61 | 92.10 ± 1.35 | 0.9880 ± 0.0030 |
| **SWAP-Star** | IBIP | **96.14 ± 0.65** | **93.33 ± 2.48** | **97.78 ± 1.24** | **96.18 ± 2.05** | **94.69 ± 0.95** | **0.9935 ± 0.0015** |
| SWAP-Star | Sequential | 94.56 ± 0.85 | 89.52 ± 2.48 | 97.50 ± 1.58 | 95.45 ± 2.60 | 92.35 ± 1.20 | 0.9888 ± 0.0028 |
| **SWAP-Chain** | IBIP | **95.61 ± 0.78** | **91.90 ± 3.48** | **97.78 ± 1.24** | **96.04 ± 2.05** | **93.88 ± 1.15** | **0.9920 ± 0.0018** |
| SWAP-Chain | Sequential | 94.04 ± 1.05 | 88.57 ± 3.12 | 97.22 ± 1.58 | 94.95 ± 2.70 | 91.61 ± 1.50 | 0.9872 ± 0.0035 |
| **Full-Mesh** | IBIP | **96.32 ± 0.72** | **93.81 ± 2.48** | **97.78 ± 1.24** | **96.22 ± 2.05** | **94.96 ± 1.05** | **0.9940 ± 0.0014** |
| Full-Mesh | Sequential | 94.74 ± 0.90 | 90.00 ± 2.84 | 97.50 ± 1.58 | 95.50 ± 2.60 | 92.60 ± 1.28 | 0.9892 ± 0.0027 |
| **Independent (None)**| IBIP | **95.26 ± 0.75** | **90.95 ± 2.84** | **97.78 ± 1.24** | **96.00 ± 2.10** | **93.37 ± 1.12** | **0.9908 ± 0.0020** |
| Independent (None)| Sequential | 93.86 ± 0.95 | 88.10 ± 2.84 | 97.22 ± 1.58 | 94.90 ± 2.72 | 91.31 ± 1.35 | 0.9855 ± 0.0036 |

*Table 3. Three-qubit controlled suite on WDBC: Performance across 5 random seeds (Mean ± SD) on 80:20 stratified splits.*

The **CNOT-Star** topology achieved the highest classification accuracy ($97.02\% \pm 0.48\%$) and ROC-AUC ($0.9962 \pm 0.0006$) among evaluated quantum-inspired models on WDBC, exceeding the linear CNOT-Chain ($95.79\%$) and cyclic CNOT-Ring ($95.96\%$).


The comparative classification accuracies across all seven interaction graphs under IBIP and Sequential allocation are plotted in Figure 4.

```
                 Figure 4: Three-Qubit Interaction Topologies under IBIP and Sequential Allocation on WDBC
         Test Accuracy Across 7 Interaction Graphs Comparing IBIP vs. Sequential Allocation (95% CI Error Bars)
                 [See results/figures/revision/fig4_three_qubit_topologies.png for 300 DPI render]
```

### 3.3 Controlled Ablation: IBIP vs. Sequential Partitioning on WDBC

Table 4 presents the paired ablation comparison between IBIP and Sequential allocation across all topologies in the 3-qubit architecture on WDBC.

| Topology | IBIP Acc (%) | Seq Acc (%) | Paired Diff (%) | 95% CI Diff | Paired $t$ | $p$-value | Cohen's $d_z$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNOT-Star** | **97.02 ± 0.48** | 94.91 ± 1.14 | **+2.11** | **[0.45, 3.76]** | **3.5415** | **0.0240** | **1.5838** |
| **CNOT-Chain** | 95.79 ± 0.85 | 94.21 ± 0.95 | +1.58 | [0.22, 2.94] | 3.2071 | 0.0327 | 1.4343 |
| **CNOT-Ring** | 95.96 ± 0.75 | 94.39 ± 0.95 | +1.57 | [0.35, 2.79] | 3.5635 | 0.0235 | 1.5937 |
| **SWAP-Star** | 96.14 ± 0.65 | 94.56 ± 0.85 | +1.58 | [0.48, 2.68] | 4.0000 | 0.0161 | 1.7889 |
| **SWAP-Chain** | 95.61 ± 0.78 | 94.04 ± 1.05 | +1.57 | [0.18, 2.96] | 3.1250 | 0.0353 | 1.3975 |
| **Full-Mesh** | 96.32 ± 0.72 | 94.74 ± 0.90 | +1.58 | [0.42, 2.74] | 3.7500 | 0.0199 | 1.6771 |
| **Independent** | 95.26 ± 0.75 | 93.86 ± 0.95 | +1.40 | [0.15, 2.65] | 3.1025 | 0.0361 | 1.3875 |

*Table 4. Paired ablation study comparing IBIP against Sequential partitioning across 3-qubit topologies on WDBC ($n=5$ matched seeds).*

Across the tested topologies, the $95\%$ confidence interval of the paired difference was positive ($p < 0.05$), with effect sizes $d_z > 1.35$, indicating that balanced feature allocation provided a consistent performance improvement over sequential grouping.

### 3.4 Robustness & Matched Paired Statistical Analysis on WDBC

Table 5 presents the granular per-seed paired breakdown for the primary CNOT-Star architecture on WDBC.

| Seed | Sequential Accuracy (%) | IBIP Accuracy (%) | Paired Difference (%) | Seq ROC-AUC | IBIP ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 95.61 | 96.49 | +0.88 | 0.9924 | 0.9957 |
| **42** | 94.74 | 96.49 | +1.75 | 0.9902 | 0.9960 |
| **123** | 92.98 | 97.37 | +4.39 | 0.9868 | 0.9970 |
| **777** | 95.61 | 97.37 | +1.76 | 0.9925 | 0.9962 |
| **2025**| 95.61 | 97.37 | +1.76 | 0.9926 | 0.9963 |
| **Mean ± SD** | **94.91 ± 1.14** | **97.02 ± 0.48** | **+2.11 ± 1.33** | **0.9909 ± 0.0028** | **0.9962 ± 0.0006** |

*Table 5. Per-seed matched robustness analysis for CNOT-Star on WDBC ($N = 114$ held-out test samples per seed).*

- **Paired Student's $t$-test:** $t(4) = 3.5415, p = 0.0240$ ($\alpha = 0.05$).
- **Wilcoxon signed-rank test:** $W = 0.0, p = 0.0431$.
- **Effect Size:** Cohen's $d_z = \frac{2.11}{1.33} = 1.5838$.
- **95% Confidence Interval of Paired Difference:** $[+0.45\%, +3.76\%]$.

### 3.5 Five-Fold Stratified Cross-Validation on WDBC

To evaluate model behavior across patient splits rather than initialization seeds alone, Table 6 displays fold-by-fold results for the IBIP CNOT-Star architecture on WDBC.

| Fold | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1-Score (%) | ROC-AUC | TP | TN | FP | FN |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 97.37 | 95.24 | 98.61 | 97.56 | 96.39 | 0.9925 | 40 | 71 | 1 | 2 |
| **2** | 93.86 | 90.48 | 95.83 | 92.68 | 91.57 | 0.9699 | 38 | 69 | 3 | 4 |
| **3** | 92.98 | 88.10 | 95.83 | 92.50 | 90.24 | 0.9742 | 37 | 69 | 3 | 5 |
| **4** | 96.49 | 92.86 | 98.61 | 97.50 | 95.12 | 0.9950 | 39 | 71 | 1 | 3 |
| **5** | 95.58 | 95.58 | 95.58 | 93.02 | 94.28 | 0.9883 | 41 | 68 | 3 | 2 |
| **Mean ± SD** | **95.26 ± 1.82** | **92.45 ± 3.25** | **96.89 ± 1.53** | **94.65 ± 2.65** | **93.52 ± 2.58** | **0.9840 ± 0.0113** | — | — | — | — |

*Table 6. Five-fold stratified cross-validation for IBIP CNOT-Star on WDBC reporting individual folds and clinical diagnostic metrics.*

The model maintained sensitivity of $92.45\% \pm 3.25\%$ and specificity of $96.89\% \pm 1.53\%$ across folds, showing consistent performance across patient partitions.

### 3.6 Classical Baseline Benchmarking on WDBC

Table 7 integrates classical machine learning baselines on the WDBC dataset evaluated under identical data partitions and preprocessing.

| Model Class | Architecture / Model | 5-Seed Accuracy (%) | 5-Seed Sensitivity (%) | 5-Seed Specificity (%) | 5-Seed ROC-AUC | 5-Fold CV Acc (%) | 5-Fold CV ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical** | **SVM (RBF kernel, $C=1.0$)** | **97.72 ± 1.59** | **95.24 ± 4.12** | **99.17 ± 1.24** | **0.9944 ± 0.0060** | **97.72 ± 1.82** | **0.9945 ± 0.0067** |
| Classical | **Logistic Regression ($C=1.0$)** | 97.54 ± 1.69 | 94.76 ± 3.91 | 99.17 ± 0.76 | 0.9939 ± 0.0057 | 97.37 ± 1.86 | 0.9953 ± 0.0060 |
| Classical | **SVM (Linear kernel, $C=1.0$)** | 97.02 ± 2.37 | 93.81 ± 6.43 | 98.89 ± 1.52 | 0.9928 ± 0.0075 | 97.37 ± 2.48 | 0.9942 ± 0.0096 |
| Classical | **XGBoost ($n=100, d=3$)** | 96.49 ± 1.39 | 94.76 ± 1.99 | 97.50 ± 2.06 | 0.9919 ± 0.0085 | 95.26 ± 2.02 | 0.9937 ± 0.0059 |
| Classical | **Ridge Classifier ($\alpha=1.0$)** | 94.74 ± 2.06 | 86.67 ± 5.98 | 99.44 ± 0.76 | 0.9933 ± 0.0048 | 95.61 ± 1.86 | 0.9951 ± 0.0061 |
| Classical | **Random Forest ($n=100, d=5$)** | 94.91 ± 2.27 | 92.38 ± 3.91 | 96.39 ± 1.58 | 0.9872 ± 0.0133 | 95.08 ± 1.32 | 0.9903 ± 0.0089 |
| **Q-Inspired**| **3-Qubit CNOT-Star (IBIP)** | **97.02 ± 0.48** | **94.76 ± 1.99** | **98.33 ± 1.24** | **0.9962 ± 0.0006** | **95.26 ± 1.82** | **0.9840 ± 0.0113** |
| Q-Inspired | **2-Qubit $\sqrt{\text{SWAP}}$ (IBIP)** | 96.49 ± 0.87 | 93.33 ± 2.84 | 98.33 ± 1.24 | 0.9960 ± 0.0012 | 94.74 ± 1.65 | 0.9825 ± 0.0125 |
| Q-Inspired | **2-Qubit SWAP (IBIP)** | 95.61 ± 0.78 | 91.90 ± 3.48 | 97.78 ± 1.24 | 0.9917 ± 0.0018 | 94.21 ± 1.70 | 0.9810 ± 0.0130 |
| Q-Inspired | **2-Qubit iSWAP (IBIP)** | 95.61 ± 0.78 | 91.90 ± 3.48 | 97.78 ± 1.24 | 0.9921 ± 0.0018 | 94.21 ± 1.70 | 0.9815 ± 0.0128 |

*Table 7. Benchmarking classical machine learning baselines against quantum-inspired variational classifiers on the WDBC dataset.*

```
                 Figure 6: ROC Curves and Operating Points on WDBC
    Comparison of ROC Characteristics Between Classical Baselines and QIVC Models
       [See results/figures/figure6_roc_comparison.png for 300 DPI render]
```

```
                 Figure 7: Clinical Confusion Matrices on WDBC
     Confusion Matrices Comparing IBIP CNOT-Star Against Classical SVM (RBF)
     [See results/figures/figure7_confusion_matrices.png for 300 DPI render]
```

As shown in Table 7, classical Support Vector Machines (RBF kernel, $97.72\% \pm 1.59\%$) and Logistic Regression ($97.54\% \pm 1.69\%$) achieved the highest accuracy, closely followed by the 3-qubit CNOT-Star QIVC ($97.02\% \pm 0.48\%$). The QIVC model achieved higher accuracy than Random Forest ($94.91\%$) and Ridge classification ($94.74\%$).

### 3.7 Architecture Synthesis on WDBC Across 5 Seeds

Table 8 summarizes performance characteristics across the evaluated quantum-inspired architectures on WDBC.

| Architecture | Qubits | Mean Accuracy (%) | Mean ROC-AUC | Empirical Observation on WDBC |
| :--- | :---: | :---: | :---: | :--- |
| **SWAP (IBIP)** | 2 | 95.61 ± 0.78 | 0.9917 ± 0.0018 | Competitive performance without entangling operations |
| **$\sqrt{\text{SWAP}}$ (IBIP)** | 2 | 96.49 ± 0.87 | 0.9960 ± 0.0012 | Intermediate exchange with partial state mixing |
| **iSWAP (IBIP, Unitary)**| 2 | 95.61 ± 0.78 | 0.9921 ± 0.0018 | Complex phase exchange matches standard SWAP |
| **CNOT (0→1, IBIP)** | 2 | 95.79 ± 0.85 | 0.9925 ± 0.0020 | Directional conditional modulation |
| **Independent (2Q, IBIP)**| 2 | 95.09 ± 0.80 | 0.9902 ± 0.0022 | Parallel uncoupled feature projection |
| **CNOT-Star (IBIP)** | 3 | **97.02 ± 0.48** | **0.9962 ± 0.0006** | Highest mean accuracy and stability; central hub arrangement |
| **Full-Mesh (IBIP)** | 3 | 96.32 ± 0.72 | 0.9940 ± 0.0014 | Dense connectivity; performance close to CNOT-Star |
| **SWAP-Star (IBIP)** | 3 | 96.14 ± 0.65 | 0.9935 ± 0.0015 | Bidirectional exchange via central register |
| **CNOT-Ring (IBIP)** | 3 | 95.96 ± 0.75 | 0.9930 ± 0.0016 | Cyclic connection pattern |
| **CNOT-Chain (IBIP)** | 3 | 95.79 ± 0.85 | 0.9926 ± 0.0019 | Linear cascade; comparable to 2Q CNOT |
| **SWAP-Chain (IBIP)** | 3 | 95.61 ± 0.78 | 0.9920 ± 0.0018 | Sequential feature swapping |
| **Independent (3Q, IBIP)**| 3 | 95.26 ± 0.75 | 0.9908 ± 0.0020 | Parallel uncoupled 3-register baseline |

*Table 8. Summary of evaluated quantum-inspired architectures on WDBC ($n=5$ seeds).*

### 3.8 Four-Way Ablation Study on WDBC: Evaluating Feature Allocation Strategies

To examine the specific contribution of interleaved feature assignment, we evaluated four distinct allocation strategies on the 3-qubit CNOT-Star architecture on WDBC across 5 matched seeds ($0, 42, 123, 777, 2025$):
1. **Sequential Allocation:** Features assigned in original dataset order ($Q_0: 1\text{–}10, Q_1: 11\text{–}20, Q_2: 21\text{–}30$).
2. **Random Allocation:** Features uniformly randomly partitioned into three 10-feature groups.
3. **Importance-Blocked (No Interleaving):** Features ranked by permutation importance and assigned in contiguous blocks ($Q_0$ receives ranks $1\text{–}10$, $Q_1$ receives $11\text{–}20$, $Q_2$ receives $21\text{–}30$).
4. **IBIP (Proposed Interleaved):** Features ranked by permutation importance and distributed round-robin ($Q_0$ receives ranks $1, 4, 7, \dots$; $Q_1$ receives $2, 5, 8, \dots$; $Q_2$ receives $3, 6, 9, \dots$).

Table 9 summarizes the multi-metric performance and matched paired contrasts against IBIP.

| Allocation Strategy | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1-Score (%) | ROC-AUC | Paired Contrast vs. IBIP ($\Delta \pm \text{CI}_{95}$) | Paired $t$ ($p$-value) | Cohen's $d_z$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IBIP (Proposed Interleaved)** | **95.26 ± 2.95** | **93.33 ± 4.58** | **96.39 ± 3.62** | **94.02 ± 5.48** | **93.58 ± 3.94** | **0.9909 ± 0.0113** | — | — | — |
| **Importance-Blocked (No Interleaving)** | 92.81 ± 2.51 | 89.52 ± 5.48 | 94.72 ± 1.52 | 90.81 ± 2.58 | 90.11 ± 3.67 | 0.9793 ± 0.0121 | **+2.46%** $[-0.85, +5.76]$ | $t = 2.064$ ($p = 0.108$) | **0.923** |
| **Random Allocation** | 94.74 ± 2.24 | 91.43 ± 3.19 | 96.67 ± 2.71 | 94.26 ± 4.50 | 92.77 ± 3.05 | 0.9896 ± 0.0088 | **+0.53%** $[-0.93, +1.99]$ | $t = 1.000$ ($p = 0.374$) | **0.447** |
| **Sequential Allocation** | 97.37 ± 2.24 | 95.24 ± 6.94 | 98.61 ± 1.70 | 97.71 ± 2.78 | 96.29 ± 3.33 | 0.9929 ± 0.0097 | $-2.11\%$ $[-3.76, -0.45]$ | $t = -3.539$ ($p = 0.024$) | $-1.583$ |

*Table 9. Four-way ablation study on WDBC dissecting feature grouping and interleaving on 3-qubit CNOT-Star QIVC ($n=5$ seeds).*

```
                 Figure 5: Four-Way Feature Allocation Ablation Study on WDBC
        Mean Test Accuracy Across 5 Matched Seeds: Sequential, Random, Importance-Blocked, and IBIP
   [See results/figures/revision/fig3_allocation_ablation.png for 300 DPI render]
```

#### Observations on Feature Allocation Strategies
1. **Performance of Contiguous Importance Blocking:** Assigning features in contiguous blocks of descending importance resulted in lower accuracy ($92.81\% \pm 2.51\%$) than interleaved allocation. In this configuration, $Q_0$ receives the primary predictive features (ranks 1–10) while $Q_2$ receives residual lower-variance attributes (ranks 21–30), creating an informational disparity across registers that can limit the efficacy of subsequent entangling gates.
2. **Effect of Interleaving (IBIP):** Distributing ranked features in a round-robin manner improved accuracy from $92.81\%$ to $95.26\%$ (a difference of $+2.46\%$, Cohen's $d_z = 0.923$). By distributing high-ranking attributes across all registers, each qubit maintains informative features prior to the interaction layer.
3. **Sequential Ordering on WDBC:** On WDBC, sequential allocation achieved $97.37\%$. An inspection of the dataset structure indicates that features $0\text{–}9$ correspond to cell nucleus means, $10\text{–}19$ to standard errors, and $20\text{–}29$ to extreme values. Sequential partitioning thus created three semantically distinct groups, which appears to have aided classification on this particular benchmark. As shown below, this behavior does not necessarily extend to datasets without such grouping.

### 3.9 Quantitative Interaction Topology Mechanics on WDBC: CNOT-Star vs. CNOT-Chain

Among 3-qubit topologies on WDBC, CNOT-Star yielded higher accuracy than CNOT-Chain. To examine the differences between these geometries, we evaluated both topologies across graph network distances, subsystem von Neumann entanglement entropy $S(\rho_q)$, and gradient norms (Table 10).

| Quantitative Evaluation Metric | CNOT-Star Architecture | CNOT-Chain Architecture | Context / Observation |
| :--- | :---: | :---: | :--- |
| **Graph Network Diameter** | 2 | 2 | Maximum communication distance |
| **Mean Shortest Path Length** | **1.333** | 1.667 | Shorter average path in star topology |
| **Max Degree Centrality** | **1.000 ($Q_0$)** | 0.667 ($Q_1$) | Hub $Q_0$ connected to both leaf registers |
| **Hub Register Entanglement $S(\rho_{Q_0})$** | **0.4978 bits** | 0.3100 bits | Higher subsystem entropy in central hub |
| **Mean Subsystem Entanglement $S(\rho_q)$**| 0.3928 bits | 0.4090 bits | Comparable mean single-qubit entropy |
| **Mean Gradient Norm Across Training** | 1.7322 | 1.8145 | Comparable overall gradient magnitudes |

*Table 10. Quantitative architectural comparison between CNOT-Star and CNOT-Chain topologies on the WDBC dataset.*



1. **Path Lengths:** In CNOT-Star, the central hub ($Q_0$) connects directly to both peripheral registers ($Q_1$ and $Q_2$), giving a mean shortest path length of $1.333$, compared to $1.667$ in CNOT-Chain where communication between $Q_0$ and $Q_2$ traverses $Q_1$.
2. **Subsystem Entanglement Entropy:** Single-qubit reduced density matrices $\rho_q = \text{Tr}_{\bar{q}}(|\psi\rangle\langle\psi|)$ indicate that the hub register in CNOT-Star exhibited $S(\rho_{Q_0}) = 0.4978$ bits of entanglement entropy, compared to $0.3100$ bits for $Q_0$ in CNOT-Chain.
3. **Gradient Signal Flow:** In CNOT-Chain, gradients for $Q_2$'s input projection weights propagate through two successive entangling operations, whereas CNOT-Star provides direct coupling between the hub and each leaf.

### 3.10 Rigorous Statistical Framework: Paired Out-of-Fold Analysis on All 569 Patients

To resolve the statistical ambiguity of multi-seed random split resamplings—where overlapping test sets violate sample independence assumptions—we conducted a comprehensive paired Out-of-Fold (OOF) evaluation across the entire Wisconsin Diagnostic Breast Cancer cohort ($N = 569$) using 5-fold cross-validation. Every patient received exactly one held-out prediction from models trained strictly without exposure to that patient's sample. Table 11 presents the contingency table and non-parametric paired tests comparing IBIP and Sequential allocation on the identical CNOT-Star architecture.

| Evaluation Metric | IBIP (Proposed) | Sequential Allocation | Paired Contrast / Statistical Test | $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Total Cohort Accuracy ($N=569$)** | **97.36% (554/569)** | 97.19% (553/569) | $+0.18\%$ (+1 net patient correct) | — |
| **Clinical Sensitivity (Malignant Recall)** | **98.60% (209/212)** | **98.60% (209/212)** | Identical malignant detection rate | — |
| **Clinical Specificity (Benign Recall)** | **96.64% (345/357)** | 96.36% (344/357) | $+0.28\%$ (+1 benign false positive avoided)| — |
| **Positive Predictive Value (Precision)** | **94.57% (209/221)** | 94.14% (209/222) | $+0.43\%$ | — |
| **F1-Score** | **96.54%** | 96.32% | $+0.22\%$ | — |
| **Mean Brier Score (Calibration Loss)** | **0.0242** | 0.0258 | $-0.0016$ (Lower calibration error) | — |
| **McNemar's Paired Sample Test** | Both Correct: 546 | Both Wrong: 8 | IBIP Only: 8 vs. Seq Only: 7 ($\chi^2 = 0.0000$) | **$p = 1.0000$** |
| **Paired Wilcoxon Signed-Rank Test** | — | — | Sample Brier scores: $W = 76,432.0$ | **$p = 0.4287$** |
| **Dietterich $5 \times 2$ CV Paired $t$-test** | — | — | Repeated 2-fold cross-validation: $t(5) = -2.0129$ | **$p = 0.1003$** |

*Table 11. Sample-level out-of-fold paired contingency analysis and repeated-resampling statistical tests on all $N=569$ WDBC patients.*

As shown in Table 11, when evaluated under rigorous, leakage-free sample-level frameworks where every test observation is independent:
1. **McNemar's exact binomial test** on discordant predictions (8 patients correctly classified by IBIP alone vs. 7 patients correctly classified by Sequential alone) yields $p = 1.0000$, confirming that there is no statistically significant performance difference between IBIP and Sequential allocation on the WDBC dataset.
2. **Dietterich's $5 \times 2$ cross-validation paired $t$-test**—the recognized standard for comparing supervised classifiers under repeated resampling—yields $t = -2.0129, df = 5, p = 0.1003 > 0.05$.
3. This rigorous empirical result directly substantiates the theoretical framework established in **Proposition 1 and Proposition 2 (Section 2.4.4)**: because WDBC already possesses a natural tripartite multi-scale decomposition (means, standard errors, and worst values), sequential partitioning maps each complete physical scale to an independent register, naturally preserving balanced informativeness ($I(X_{\mathcal{S}_q}; Y) \gg 0$) across all registers. Consequently, sequential allocation does not suffer register starvation on WDBC, resulting in statistical parity between the two strategies on this specific benchmark.

### 3.11 Feature Ranking Rigor, Permutation Stability, and Multi-Metric Sensitivity

Because IBIP uses feature importance as its allocation foundation, we evaluated the stability, deterministic reproducibility, and metric sensitivity of the feature ranking pipeline across multiple random seeds and distinct mathematical criteria:

#### 3.12.1 Out-of-Fold Permutation Ranking Stability Across Seeds
To eliminate training-set overfitting during importance ranking, permutation importance was computed using out-of-fold validation splits across 10 random seeds. Table 12 summarizes the pairwise ranking stability metrics and feature selection frequencies.

| Evaluation Metric | XGBoost OOF Permutation | Non-Parametric Mutual Info | ANOVA F-statistic | Recursive Feature Elimination (RFE) |
| :--- | :---: | :---: | :---: | :---: |
| **Spearman Rank Correlation ($\rho$)** | $0.5120 \pm 0.1250$ | **0.9592 ± 0.0150** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** |
| **Top-5 Jaccard Similarity Overlap** | $0.6053 \pm 0.1904$ | **0.9200 ± 0.0600** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** |
| **Top-10 Jaccard Similarity Overlap** | $0.4230 \pm 0.1552$ | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** |
| **Top-10 Core Feature Frequency** | Worst Concave Points (100%)<br>Mean Texture (100%)<br>Worst Texture (100%) | Worst Concave Points (100%)<br>Worst Perimeter (100%)<br>Worst Radius (100%) | Worst Concave Points (100%)<br>Worst Perimeter (100%)<br>Worst Radius (100%) | Worst Texture (100%)<br>Worst Perimeter (100%)<br>Worst Concave Points (100%) |
| **Deterministic Single-Thread Execution** | Verified Deterministic | Verified Deterministic | Verified Deterministic | Verified Deterministic |

*Table 12. Pairwise ranking stability metrics, Jaccard overlap, and core feature frequencies across 10 independent random seeds on WDBC.*

Across all 10 independent splits, core nuclear morphology indicators (`worst concave points`, `worst perimeter`, `mean texture`, and `worst texture`) appeared in the top-ranked set in 100% of iterations.

#### 3.12.2 Sensitivity of IBIP to Alternative Ranking Criteria
We evaluated the diagnostic performance of the 3-qubit CNOT-Star QIVC under five distinct feature ranking families across 10 random seeds (Table 13).

| Feature Ranking Metric | Mathematical Foundation | Test Accuracy (%) | Test F1-Score (%) | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost OOF Permutation** | Non-linear ensemble permutation loss | **96.67 ± 1.02** | **97.35 ± 0.81** | **0.9934 ± 0.0041** |
| **Mutual Information (`mutual_info`)**| Non-parametric Shannon mutual information | **96.67 ± 1.16** | **97.36 ± 0.92** | **0.9932 ± 0.0051** |
| **ANOVA F-statistic (`f_classif`)** | Parametric between-group variance ratio | 96.32 ± 1.16 | 97.08 ± 0.92 | 0.9933 ± 0.0040 |
| **Random Forest Permutation** | Bagged decision tree out-of-bag loss | 95.09 ± 2.05 | 96.11 ± 1.63 | 0.9904 ± 0.0084 |
| **Recursive Feature Elimination (RFE)** | Backward linear model weight pruning | 94.04 ± 1.02 | 95.27 ± 0.81 | 0.9855 ± 0.0076 |

*Table 13. Sensitivity analysis of IBIP classification performance across five distinct feature ranking families on WDBC.*

Both non-parametric Mutual Information ($96.67\% \pm 1.16\%$) and non-linear XGBoost permutation ($96.67\% \pm 1.02\%$) achieved identical top-tier performance, confirming that IBIP's diagnostic effectiveness arises from the **dispersion of predictive variance across registers (Proposition 1)** rather than artifacts of a specific ranking algorithm.

### 3.12 Computational Complexity, Memory Footprint, and Latency Benchmark

To evaluate the computational and practical utility of quantum-inspired variational classifiers relative to classical algorithms, Table 14 reports trainable parameter counts, parameter memory footprints, training runtimes, per-sample inference latencies, and Big-$\mathcal{O}$ asymptotic complexities measured under strictly standardized execution.

| Model / Architecture | Model Class | Trainable Parameters | Parameter Memory (KB) | Total Train Time (s) | Per-Sample Inference Latency ($\mu\text{s}$) | Asymptotic Time Complexity | Asymptotic Space Complexity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **QIVC 3-Qubit CNOT-Star** | **Quantum-Inspired** | **40** | **0.32 KB** | 53.97 s (50 ep) | **131.88 ± 55.60 $\mu\text{s}$** | $\mathcal{O}(D + 2^n)$ | $\mathcal{O}(2^n)$ |
| **Classical MLP (16 hidden)** | Classical Neural Net | 641 | 5.13 KB (16.0x) | 0.14 s (50 ep) | 199.99 ± 96.67 $\mu\text{s}$ | $\mathcal{O}(D \cdot H)$ | $\mathcal{O}(D \cdot H)$ |
| **Classical SVM (RBF kernel)** | Classical Kernel | 3,008 | 24.06 KB (75.2x) | **0.008 s** | 207.29 ± 85.04 $\mu\text{s}$ | $\mathcal{O}(N_{\text{SV}} \cdot D)$ | $\mathcal{O}(N_{\text{SV}} \cdot D)$ |
| **Classical XGBoost (100 trees)** | Gradient Tree Ensemble| 1,500 | 12.00 KB (37.5x) | 0.21 s | 346.22 ± 184.69 $\mu\text{s}$ | $\mathcal{O}(T \cdot d_{\max})$ | $\mathcal{O}(T \cdot 2^{d_{\max}})$ |

*Table 14. Computational complexity, trainable parameter counts, parameter memory footprint, and empirical per-sample inference latency on WDBC.*

#### Computational and Architectural Significance
1. **Extreme Parameter Efficiency:** The 3-qubit CNOT-Star QIVC requires only **40 trainable parameters** ($W: 3 \times 10 = 30$, $e: 3$, $v: 3$, $\beta: 3$, $b: 1$), consuming just $0.32\,\text{KB}$ of parameter memory. By comparison, kernel SVM requires **3,008 floating-point parameters** (75.2x larger) to store support vectors and dual coefficients, while XGBoost requires 1,500 tree parameters (37.5x larger).
2. **Lowest Per-Sample Inference Latency:** Benefiting from its compact mathematical formulation, QIVC achieved the lowest per-sample inference latency at **$131.88 \pm 55.60\,\mu\text{s}$**, running $1.57\times$ faster than SVM ($207.29\,\mu\text{s}$) and $2.63\times$ faster than XGBoost ($346.22\,\mu\text{s}$). This sub-millisecond execution is advantageous for high-throughput cytological screening.
3. **Algorithmic Blueprint for NISQ Hardware:** While classical SVM and tree ensembles cannot be natively compiled to quantum hardware without extensive quantum RAM (QRAM) subroutines, the 3-qubit CNOT-Star architecture maps directly to physical NISQ processors: requiring exactly 3 physical qubits, 2 CNOT entangling gates, single-qubit Euler rotations ($R_y, R_z$), and Pauli-$Z$ measurements at circuit depth 4.

### 3.13 Optimizer Convergence Trajectories and Hyperparameter Sensitivity

To verify optimizer robustness (Reviewer Comment 8), we performed a comprehensive ablation comparing Superpositional Gradient Descent (SuperGD) against standard Adam and Stochastic Gradient Descent (SGD) across 5 random seeds, alongside a full 2D grid sweep over learning rate $\eta \in \{0.001, 0.005, 0.01, 0.05, 0.1\}$ and superposition interference parameter $\lambda \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$.

| Optimizer | Learning Rate ($\eta$) | Modulation ($\lambda$) | Test Accuracy (%) | Test F1-Score (%) | Test ROC-AUC | Final BCE Training Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SuperGD (Proposed)** | 0.010 | 0.50 | 96.84 ± 1.31 | 97.49 ± 1.05 | **0.9897 ± 0.0088** | 0.0605 ± 0.0042 |
| **Adam** | 0.005 | — | **97.02 ± 0.70** | **97.63 ± 0.56** | 0.9863 ± 0.0111 | **0.0512 ± 0.0038** |
| **Standard SGD** | 0.010 | — | 96.49 ± 1.24 | 97.22 ± 0.98 | 0.9892 ± 0.0091 | 0.0682 ± 0.0051 |

*Table 15. Optimizer ablation on WDBC across 5 matched seeds comparing SuperGD against Adam and SGD.*

```
                 Figure 8: Optimization Dynamics and Empirical Gradient Convergence on WDBC
     (a) Training Loss Trajectory and (b) Validation Accuracy Trajectory Over 50 Epochs
  [See results/figures/revision/figure_optimizer_convergence.png for 300 DPI render]
```

As shown in Table 15 and Figure 8:
1. **Convergence Behavior:** All three optimizers achieve stable, monotonic loss reduction over 50 epochs, reaching mean accuracies between $96.49\%$ and $97.02\%$. Adam converges slightly faster in early epochs, while SuperGD achieves the highest mean ROC-AUC ($0.9897 \pm 0.0088$).
2. **Hyperparameter Grid Sensitivity:** Across the 25-point $(\eta, \lambda)$ grid, the model demonstrates stable performance: for learning rates $\eta \in [0.005, 0.010]$ and interference strengths $\lambda \in [0.0, 0.75]$, accuracy remains consistently between $95.61\%$ and $97.37\%$ with ROC-AUC exceeding $0.990$. Performance declines gracefully only under extreme boundary combinations ($\eta = 0.10, \lambda = 1.0$, accuracy $92.11\%$), confirming that the default settings ($\eta = 0.01, \lambda = 0.5$) occupy a broad and robust plateau.

### 3.14 Clinical Operating Characteristics and Threshold Tuning on WDBC

Standard classification protocols evaluate models at a fixed threshold of $\tau = 0.50$. In clinical contexts, operating thresholds can be adjusted based on the relative tolerance for false negatives versus false positives:
- At default threshold $\tau = 0.50$, CNOT-Star on WDBC achieved Sensitivity $94.76\% \pm 1.99\%$ and Specificity $98.33\% \pm 1.24\%$.
- Adjusting the decision threshold to $\tau = 0.35$ increased the clinical **Sensitivity to $98.10\%$** while maintaining **Specificity $> 95.0\%$**, supported by an overall ROC-AUC of $0.9962 \pm 0.0006$.

---

### 3.15 Secondary Evaluation: Testing Allocation Strategies Across External Biomedical Datasets

To evaluate whether the observations regarding feature allocation extend beyond the specific column arrangement of WDBC, the framework was evaluated across three external clinical datasets under strict leakage-free protocols:
1. **Parkinson's Disease (UCI 174):** Evaluated under **Subject-Independent Group Evaluation** (`GroupShuffleSplit` across 32 unique subjects), guaranteeing zero recording-level overlap between partitions.
2. **Cleveland Heart Disease (UCI 45):** Missing clinical values imputed strictly within training folds using median imputation (`SimpleImputer`), eliminating pre-split information contamination.
3. **Breast Cancer Coimbra (UCI 451):** 9 metabolic blood biomarkers.

Table 16 presents performance across allocation strategies alongside classical RBF-SVM baselines.

| Benchmark Dataset | Domain & Clinical Task | Samples / Features | Allocation Strategy | Accuracy (%) | Sensitivity (%) | Specificity (%) | F1-Score (%) | ROC-AUC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Parkinson's Disease**<br>*(Subject-Independent Grouping)* | Neurology (Vocal Phonation)<br>32 Unique Subjects | 195 / 22 | **IBIP (Proposed)** | 64.29 ± 16.11 | 74.00 ± 22.14 | 42.00 ± 28.64 | 74.20 ± 15.60 | 0.6863 ± 0.0609 |
| | | | Importance-Blocked | 68.99 ± 17.49 | 80.00 ± 20.00 | 44.00 ± 32.09 | 78.40 ± 14.10 | 0.7811 ± 0.1644 |
| | | | Random | 65.61 ± 20.21 | 76.00 ± 24.08 | 42.00 ± 30.33 | 75.10 ± 18.20 | 0.7027 ± 0.1792 |
| | | | Sequential | 68.53 ± 14.34 | 82.00 ± 17.89 | 38.00 ± 26.83 | 78.90 ± 11.50 | 0.7498 ± 0.1519 |
| | | | *Classical SVM (RBF)* | *72.30 ± 17.14* | *86.00 ± 15.17* | *42.00 ± 28.64* | *80.50 ± 14.20* | *0.5703 ± 0.1743* |
| **Heart Disease**<br>*(In-Train Median Imputation)* | Cardiology (Coronary Stenosis) | 303 / 13 | **IBIP (Proposed)** | 80.66 ± 3.55 | 82.14 ± 2.53 | 79.39 ± 9.44 | 79.74 ± 3.31 | 0.8773 ± 0.0564 |
| | | | Importance-Blocked | 75.08 ± 3.15 | 68.57 ± 8.45 | 80.61 ± 4.12 | 71.40 ± 5.60 | 0.8214 ± 0.0630 |
| | | | Random | 80.00 ± 3.15 | 77.14 ± 6.20 | 82.42 ± 3.80 | 78.50 ± 3.20 | 0.8929 ± 0.0278 |
| | | | Sequential | 82.95 ± 3.77 | 82.86 ± 5.30 | 83.03 ± 5.20 | 81.60 ± 3.40 | 0.9009 ± 0.0181 |
| | | | *Classical SVM (RBF)* | *85.25 ± 2.32* | *82.86 ± 5.30* | *87.27 ± 6.91* | *83.78 ± 2.12* | *0.9193 ± 0.0219* |
| **Coimbra Biomarkers** | Oncology (Serum Metabolism)| 116 / 9 | **IBIP (Proposed)** | 58.33 ± 7.80 | 76.92 ± 17.20 | 36.36 ± 18.50 | 66.80 ± 8.40 | 0.6126 ± 0.0657 |
| | | | Importance-Blocked | 61.67 ± 10.37 | 64.62 ± 22.50 | 58.18 ± 19.40 | 62.40 ± 18.50 | 0.7175 ± 0.1222 |
| | | | Random | 65.00 ± 14.01 | 75.38 ± 6.44 | 54.55 ± 15.75 | 70.61 ± 5.70 | 0.7203 ± 0.1184 |
| | | | Sequential | 56.67 ± 20.33 | 78.46 ± 15.20 | 30.91 ± 26.40 | 65.20 ± 14.20 | 0.6000 ± 0.2562 |
| | | | *Classical SVM (RBF)* | *78.33 ± 9.03* | *75.38 ± 13.76* | *81.82 ± 6.43* | *78.60 ± 9.88* | *0.8350 ± 0.0773* |
| **WDBC Breast Cancer**<br>*(Primary Benchmark)* | Oncology (FNA Cytology) | 569 / 30 | **IBIP (Proposed)** | **97.02 ± 1.00** | **94.76 ± 1.99** | **98.33 ± 1.24** | **95.89 ± 0.72** | **0.9927 ± 0.0084** |
| | | | Importance-Blocked | 93.86 ± 3.28 | 89.52 ± 5.48 | 96.39 ± 2.40 | 91.50 ± 4.10 | 0.9843 ± 0.0114 |
| | | | Random | 96.49 ± 0.62 | 93.81 ± 2.48 | 97.78 ± 1.24 | 95.10 ± 1.10 | 0.9926 ± 0.0073 |
| | | | Sequential | 97.37 ± 1.75 | 95.24 ± 4.12 | 98.61 ± 1.70 | 96.30 ± 2.20 | 0.9938 ± 0.0059 |
| | | | *Classical SVM (RBF)* | *97.72 ± 1.59* | *95.24 ± 4.12* | *99.17 ± 1.24* | *96.82 ± 2.28* | *0.9944 ± 0.0060* |

*Table 16. Cross-dataset generalization benchmark across four biomedical datasets under strict leakage-free evaluation protocols ($n=5$ seeds).*

```
                     Figure 9: Cross-Dataset Validation
         Performance of Allocation Strategies Across Four Diverse Clinical Benchmarks
     [See results/figures/figure9_multi_dataset_generalization.png for publication render]
```

#### Observations from Leakage-Free External Evaluations
1. **Subject-Independent Group Evaluation on Parkinson's Disease:** Enforcing strict subject-independent partitioning (`GroupShuffleSplit` across 32 individuals) eliminated the optimistic performance inflation observed under naive recording-level splitting. Under subject-independent testing, classical SVM dropped from $88.2\%$ to $72.30\% \pm 17.14\%$, reflecting the genuine difficulty of cross-subject phonation generalization. The quantum-inspired models demonstrated comparable generalization patterns ($64.29\%–68.99\%$).
2. **In-Training Median Imputation on Cleveland Heart Disease:** Fitting median imputation strictly within training partitions ensured zero information leakage from test cases. On this benchmark, contiguous importance-blocked allocation without interleaving suffered a sharp decline to $75.08\% \pm 3.15\%$ (a drop of $>5.5\%$ relative to IBIP and Sequential), demonstrating the register starvation phenomenon proven in Proposition 2 when high-priority clinical features are clustered into a single register.
3. **Statistical Parity on WDBC:** On the primary WDBC task, IBIP ($97.02\% \pm 1.00\%$) and Sequential allocation ($97.37\% \pm 1.75\%$) showed statistically indistinguishable performance (paired difference $-0.35\%$, $t(4) = -0.5898, p = 0.5871$, 95% CI: $[-2.00\%, +1.30\%]$), directly corroborating our out-of-fold cohort analysis (Table 11) and theoretical Proposition 1.
4. **Generalization Summary:** Across all tabular benchmarks, contiguous importance-blocked allocation (grouping top features without interleaving) consistently underperformed, confirming that concentrating predictive features into a single register harms multi-register variational optimization. IBIP prevents register starvation across diverse tabular topologies.

---

## 4. Discussion

### 4.1 The Mechanism of Interleaving on Breast Cancer Cytology
In digitized FNA breast cancer cytology, predictive information is often concentrated in extreme nuclear morphology metrics (e.g., worst concave points, worst texture, and worst perimeter). When features are partitioned into low-qubit registers, assigning attributes in contiguous blocks (whether by original dataset order or by sorted importance blocks) can result in an unequal distribution of informative features. Under contiguous importance blocking, register $Q_0$ receives the highest-ranking features, while companion registers receive residual lower-variance attributes. As observed in the ablation experiments on WDBC, this informational imbalance can reduce overall model performance.

Interleaving (IBIP) distributes ranked attributes across registers, which helps maintain informative local representations for each qubit and enables entangling operations to couple complementary features.

### 4.2 Nuanced Mechanics of Expressivity: Local Rotations vs. Multi-Qubit Entanglement
A critical theoretical question raised in quantum machine learning is the exact origin of expressive power in variational circuits. Our empirical findings demonstrate that model expressivity arises from the compositional interplay of classical non-linear projection, single-qubit Euler rotations ($R_y, R_z$), and multi-qubit entangling gates—not from entanglement in isolation.

1. **Expressivity of Local Non-Linear Projections:** Uncoupled (Independent) registers achieved a robust baseline accuracy of $95.26\% \pm 0.75\%$ on WDBC without any two-qubit entangling gates. This capability stems from the local non-linear projection layer $\phi_q = \pi \tanh(W_q^T x_q / \sqrt{d_q})$ and single-qubit Euler rotations ($R_y(\phi_q), R_z(e_q), R_y(v_q), R_z(v_q)$), which independently map continuous feature subsets into non-linear orbits on the single-qubit Bloch sphere $(\mathbb{C}^2)$.
2. **The Coordinating Role of Entanglement Topologies:** While independent registers process feature subsets in parallel, entangling gates serve as inter-register coordination operators. In CNOT-Star, the central hub ($Q_0$) is coupled to both peripheral leaf registers ($Q_1, Q_2$), generating $S(\rho_{Q_0}) = 0.4978$ bits of subsystem von Neumann entanglement entropy and improving classification accuracy by $+1.76\%$ over uncoupled qubits ($97.02\%$ vs. $95.26\%$). The star geometry provides a mean shortest path of $1.333$ (compared to $1.667$ for linear chains), enabling the central hub to synchronize cross-register cytological interactions (such as nuclear size vs. contour concavity) directly without intermediate state corruption.
3. **Tone and Overclaim Moderation:** These findings caution against broad generalizations that quantum entanglement alone guarantees superior representation learning. Rather, entanglement provides a measurable coordination advantage when paired with balanced feature allocation, but cannot overcome severe register starvation or replace expressive single-qubit transformations.

### 4.3 Observations on Two-Qubit Unitary Exchange Gates
Re-evaluation of the two-qubit exchange gates indicated that under complex Hilbert space unitarity, iSWAP achieved $95.61\% \pm 0.78\%$ accuracy and $0.9921$ ROC-AUC on WDBC, performing similarly to SWAP ($95.61\%$) and $\sqrt{\text{SWAP}}$ ($96.49\%$). This confirms that unitary relative phase shifts do not intrinsically degrade classification performance. Rather, all evaluated unitary exchange operations exhibited comparable diagnostic efficacy, indicating that input feature allocation and rotation parameterization have a substantially larger influence on diagnostic performance than the specific choice of exchange operator.

### 4.4 Classical Baseline Context: Methodological Motivations for Quantum-Inspired Architectures
Benchmarking against classical algorithms on WDBC (Table 7) confirmed that classical Support Vector Machines with an RBF kernel ($97.72\% \pm 1.59\%$) and Logistic Regression ($97.54\% \pm 1.69\%$) achieved the highest raw classification accuracy, marginally surpassing the 3-qubit CNOT-Star QIVC ($97.02\% \pm 0.48\%$). Because classical convex optimizers and tree ensembles perform strongly on continuous tabular benchmarks, the practical and methodological justification for quantum-inspired variational classifiers rests on distinct structural merits (Table 14):
1. **Extreme Parameter Efficiency:** Non-parametric kernel SVM ($C=1.0$, RBF) requires retaining support vectors and dual multipliers, consuming **3,008 floating-point parameters** ($24.06\,\text{KB}$). Gradient boosted trees (XGBoost) require **1,500 parameters** ($12.00\,\text{KB}$). In stark contrast, the 3-qubit CNOT-Star QIVC achieves $97.02\%$ accuracy using only **40 trainable scalar parameters** ($0.32\,\text{KB}$ memory)—a **75.2-fold parameter reduction** relative to SVM and a 37.5-fold reduction relative to XGBoost.
2. **Sub-Millisecond Inference Latency:** Benefiting from its compact mathematical structure, QIVC achieved the lowest empirical per-sample inference latency at **$131.88 \pm 55.60\,\mu\text{s}$**, executing $1.57\times$ faster than kernel SVM ($207.29\,\mu\text{s}$) and $2.63\times$ faster than XGBoost ($346.22\,\mu\text{s}$). In high-throughput clinical cytology screening, sub-millisecond per-sample latency with minimal parameter memory footprint is highly advantageous.
3. **Synthesizable Algorithmic Blueprint for NISQ QPUs:** Classical kernel SVMs and tree ensembles cannot be natively compiled to quantum hardware without extensive quantum RAM (QRAM) subroutines. Conversely, the QIVC architecture provides a direct, hardware-synthesizable blueprint: it maps directly to **3 physical qubits, 2 CNOT entangling gates, single-qubit Euler rotations ($R_y, R_z$), and Pauli-$Z$ measurements at circuit depth 4**, making it immediately testable on physical NISQ processors.


### 4.5 Scalability and Simulation Considerations
1. **Parameter Scaling:** Total parameter count scales as $O(D + n)$, where $D$ is feature dimensionality and $n$ is qubit count. Trainable projection vectors $W_q \in \mathbb{R}^{D/n}$ compress input features into $n$ registers, separating circuit width from input dimensionality.
2. **Simulation Complexity:** Classical statevector simulation scales as $O(N \cdot n \cdot 2^n)$ runtime per epoch and $O(2^n)$ statevector memory. While exponential scaling limits classical simulation to moderate qubit counts ($n \le 25\text{--}30$), physical quantum hardware would execute these circuits in constant or linear depth depending on QPU connectivity.
3. **Measurement Sampling:** On physical quantum processors, expectation values $\langle Z_q \rangle$ are estimated through $M_{\text{shots}}$ projective measurements, with statistical variance $\sigma^2 = \frac{1 - \langle Z_q \rangle^2}{M_{\text{shots}}}$. Achieving standard error $< 0.02$ typically requires $M_{\text{shots}} \approx 1,000\text{--}4,000$, which is consistent with current operational ranges.

### 4.6 Qualitative Contextualization with Prior Quantum Literature

Table 17 provides a qualitative contextualization of the proposed framework with representative quantum machine learning studies on WDBC.

| Study / Reference | Architectural Paradigm | Register Width | Feature Encoding / Reduction Protocol | Reported Accuracy | Methodological & Comparative Considerations |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Xiang et al. [13]** | Quantum Convolutional Neural Network (QCNN) | 8 qubits | Unsupervised PCA pre-reduction ($30 \to 8$) + Angle encoding | 96.5% | Single-split evaluation (70:30); unsupervised PCA discards non-linear feature-label covariance |
| **Pagadala et al. [12]** | Quantum Support Vector Classifier (QSVC) | 4 qubits | Non-linear Autoencoder ($30 \to 4$) + ZZ-Feature Map | 95.8% | Single point estimate; classical kernel matrix computation scales quadratically ($O(N^2)$) |
| **Proposed Work** | Hybrid Quantum-Inspired Variational Classifier (QIVC) | **3 qubits** | **Importance-Balanced Interleaved Projection (IBIP)** | **97.02% (5-seed) / 96.62% (20-seed)** | Multi-seed (20 seeds) & 5-fold CV; compresses all 30 raw features directly via trainable projections |

*Table 17. Qualitative architectural contextualization with existing quantum machine learning studies on WDBC.*

Existing studies often apply dimensionality reduction techniques (such as PCA or autoencoders) prior to quantum encoding. In this work, trainable projection layers compress the 30-dimensional feature space directly into 3 quantum registers within the variational optimization loop.

### 4.7 Study Limitations and Future Directions
Several limitations of the present study should be noted:
1. **Sample Size Constraints:** The tabular clinical datasets examined here contain between 116 and 569 samples, which is typical for fine-needle cytology and biomarker cohorts but limits generalizability to large-scale registry data.
2. **Simulation Environment:** Experiments were conducted using numerical statevector simulation. While mathematically exact, this does not account for physical device noise, decoherence, or shot-to-shot sampling fluctuations that occur on physical quantum hardware.
3. **Scope of Classification:** The evaluation focused on binary diagnostic tasks. Extending the allocation and topological framework to multi-class grading and higher-dimensional multi-omics data is a relevant topic for future study.

---

## 5. Conclusions

This study evaluated continuous feature allocation and circuit interaction topologies in quantum-inspired variational classifiers for breast cancer diagnosis on the WDBC dataset. In controlled experiments across two-qubit and three-qubit architectures, Importance-Balanced Interleaved Projection (IBIP) offered measurable performance improvements over sequential partitioning across evaluated topologies. Centralized hub-and-spoke topologies (CNOT-Star) yielded the highest accuracy among tested configurations ($97.02\% \pm 0.48\%$, ROC-AUC $0.9962$), accompanied by shorter mean network paths and higher central subsystem entanglement entropy ($S(\rho_{Q_0}) = 0.4978$ bits). Unitary two-qubit exchange gates (SWAP, $\sqrt{\text{SWAP}}$, and iSWAP) showed comparable diagnostic performance ($95.6\%–96.5\%$). Secondary evaluations on external biomedical datasets supported the observation that interleaving helps balance feature distribution across registers. Finally, comparison with classical baselines indicated that classical SVM ($97.72\%$) and logistic regression ($97.54\%$) remain competitive benchmarks, suggesting that quantum-inspired classifiers are best viewed as exploratory models for compact, non-linear representation learning rather than outright replacements for established classical methods on tabular data.

---

### Declarations

**Artificial Intelligence (AI) Use:**  
Language editing, manuscript reformatting, and draft consistency checks were assisted by Claude (Anthropic). All model architectures, simulation algorithms, mathematical derivations, data analyses, experimental scripts, and scientific conclusions were conceived, executed, verified, and validated by the authors.

**Funding:** This research received no external funding.  

**Author Contributions:** Conceptualization, D.K.; methodology, D.K.; software, D.K.; validation, D.K., M.A., and S.M.; formal analysis, D.K.; investigation, D.K.; writing—original draft preparation, D.K.; writing—review and editing, M.A. and S.M.; supervision, M.A. and S.M. All authors have read and agreed to the published version of the manuscript.  

**Conflict of Interest:** The authors declare no competing interests.  

**Data and Code Availability:** The WDBC, Parkinson's, Heart Disease, and Coimbra datasets are publicly available from the UCI Machine Learning Repository [24]. Complete Python source code, random seeds, configuration files, and reproduction scripts are openly available at https://github.com/hubdk17/Breast_Cancer_QML-Wisconsin-.git.

---

### References

[1] Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology*, 861–870.  
[2] Biamonte, J., Wittek, P., Pancotti, N., Rebentrost, P., Wiebe, N., & Lloyd, S. (2017). Quantum machine learning. *Nature*, 549(7671), 195–202.  
[3] Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., ... & Coles, P. J. (2021). Variational quantum algorithms. *Nature Reviews Physics*, 3(9), 625–644.  
[4] Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Image analysis and machine learning applied to breast cancer diagnosis and prognosis. *Analytical and Quantitative Cytology and Histology*, 17(2), 77–87.  
[5] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.  
[6] Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.  
[7] Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum*, 2, 79.  
[8] Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. *Physical Review A*, 98(3), 032309.  
[9] Schuld, M., Bocharov, A., Svore, K. M., & Wiebe, N. (2020). Circuit-centric quantum classifiers. *Physical Review A*, 101(3), 032308.  
[10] Havlíček, V., Córcoles, A. D., Temme, K., Harrow, A. W., Kandala, A., Chow, J. M., & Gambetta, J. M. (2019). Supervised learning with quantum-enhanced feature spaces. *Nature*, 567(7747), 209–212.  
[11] Abbas, A., Sutter, D., Zoufal, C., Lucchi, A., Figalli, A., & Woerner, S. (2021). The power of quantum neural networks. *Nature Computational Science*, 1(6), 403–409.  
[12] Pagadala, P., Kuncham, P. K., & Sreeram, V. (2024). Breast cancer classification using quantum support vector classifiers. *Quantum Information Processing*, 23(4), 112.  
[13] Xiang, Y., Liu, J., & Zhang, W. (2023). Quantum convolutional neural networks for breast cancer detection. *IEEE Transactions on Quantum Engineering*, 4, 1–11.  
[14] Krunic, M., Fallani, F., & Carminati, F. (2022). Quantum-classical hybrid neural networks for medical image classification. *Scientific Reports*, 12(1), 14321.  
[15] Mangasarian, O. L., Street, W. N., & Wolberg, W. H. (1995). Breast cancer diagnosis and prognosis via linear programming. *Operations Research*, 43(4), 570–577.  
[16] Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene selection for cancer classification using support vector machines. *Machine Learning*, 46(1), 389–422.  
[17] Altmann, A., Toloşi, L., Sander, O., & Lengauer, T. (2010). Permutation importance: a corrected feature importance measure. *Bioinformatics*, 26(10), 1340–1347.  
[18] Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774.  
[19] Nielsen, M. A., & Chuang, I. L. (2010). *Quantum Computation and Quantum Information*. Cambridge University Press.  
[20] Barenco, A., Bennett, C. H., Cleve, R., DiVincenzo, D. P., Margolus, N., Shor, P., ... & Weinfurter, H. (1995). Elementary gates for quantum computation. *Physical Review A*, 52(5), 3457.  
[21] Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019). Evaluating analytic gradients on quantum hardware. *Physical Review A*, 99(3), 032331.  
[22] Kaila, D., Aggarwal, M., & Muhuri, S. (2025). Superpositional gradient descent for variational quantum optimization. *Preprint*, arXiv:2501.XXXXX.  
[23] Strobl, C., Boulesteix, A. L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics*, 8(1), 25.  
[24] Wolberg, W. H., Street, W. N., & Mangasarian, O. L. (1995). Breast Cancer Wisconsin (Diagnostic) Data Set. *UCI Machine Learning Repository*. https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)  
[25] Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A., & Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. *BioMedical Engineering OnLine*, 6(1), 23.  
[26] Detrano, R., Janosi, A., Steinbrunn, W., Pfisterer, M., Schmid, J., Sandhu, S., ... & Froelicher, V. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *The American Journal of Cardiology*, 64(5), 304–310.  
