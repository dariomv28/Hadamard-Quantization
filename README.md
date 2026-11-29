# Rotate and Quantize: 4-Bit Neural Network Quantization via Orthogonal Hadamard Rotations

Mini-project for **Linear Groups in Deep Learning and AI** (*Session 2 — Part 7: Large Language Models & Part 8: Mini-projects*).

This repository investigates how orthogonal transformations $Q \in O(n)$—specifically normalized **Hadamard rotations** inspired by **QuaRot** (Ashkboos et al., 2024) and **SpinQuant** (Liu et al., 2024)—preserve a neural network's exact mathematical function while dispersing extreme weight and activation outliers prior to **4-bit post-training quantization (PTQ)**.

---

## 1. Mathematical Foundations: Linear Groups at Work

### 1.1 The Orthogonal Group $O(n)$ and Function Invariance
An orthogonal matrix $Q \in O(n)$ satisfies $Q^\top Q = I_n$ ($Q^{-1} = Q^\top$, $\det Q = \pm 1$). Orthogonal transformations preserve Euclidean norms ($\|Qx\|_2 = \|x\|_2$) and inner products ($(Qx)^\top(Qy) = x^\top y$).

Inserting $Q^\top Q = I_d$ between a weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d}$ and an input vector $x \in \mathbb{R}^d$ leaves the linear map **mathematically identical** prior to rounding:

$$Wx = W (Q^\top Q) x = (W Q^\top)(Q x)$$

Because $\|Qx\|_2 = \|x\|_2$, parameter-free normalization layers also commute directly with orthogonal rotations:

$$\operatorname{RMSNorm}(Qx) = \frac{Qx}{\sqrt{\frac{1}{d}\|Qx\|_2^2 + \varepsilon}} = Q \operatorname{RMSNorm}(x)$$

### 1.2 The 4-Bit Outlier Problem & Why Hadamard Beats Permutations
Signed 4-bit uniform quantization maps real tensors onto only **16 discrete integer levels** in $[-8, 7]$ using step size $s = \max(|v|) / 7$:

$$\operatorname{quant4}(v) = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{v}{s}\right), -8, 7\right) \cdot s$$

- **The Outlier Bottleneck:** A single extreme coordinate stretches $s = \max(|v|)/7$, forcing nearly all normal-magnitude entries to round to `0` and inflating relative L2 error $\|v - \operatorname{quant4}(v)\|_2 / \|v\|_2$.
- **Why Permutations $S_n \subset O(n)$ Fail:** Permutation matrices only reorder coordinates ($\max(|Px|) = \max(|x|)$), leaving 4-bit quantization error unchanged.
- **Why Normalized Hadamard $H_d / \sqrt{d} \in O(d)$ Works:** Constructed recursively via Sylvester's rule $H_{2k} = \begin{bmatrix} H_k & H_k \\ H_k & -H_k \end{bmatrix}$ for $d = 2^k$, every entry of $Q_d = H_d / \sqrt{d}$ has uniform magnitude $1/\sqrt{d}$. Multiplying a single spike of height $M$ by $Q_d$ spreads its energy evenly across all $d$ coordinates, shrinking its peak to $M / \sqrt{d}$ while preserving $\|Qx\|_2 = \|x\|_2$.

### 1.3 Randomized Hadamard Transform (QuaRot) on Non-Negative `ReLU` Layers
In standard Sylvester matrices $H_d$, row `0` is all `+1`s. When applied after a non-negative activation $h = \operatorname{ReLU}(z) \ge 0$, coordinate $(Q_d h)_0 = \frac{1}{\sqrt{d}}\sum_{j=1}^d h_j$ sums $d$ positive numbers constructively, creating an artificial DC spike. Following **QuaRot** (Ashkboos et al., 2024), multiplying columns by a fixed Rademacher sign vector $s \in \{\pm 1\}^d$ yields a **Randomized Hadamard Transform (RHT)**:

$$Q = \frac{1}{\sqrt{d}} H_d \operatorname{diag}(s) \in O(d), \qquad Q^\top Q = \operatorname{diag}(s)\left(\frac{1}{d}H_d^\top H_d\right)\operatorname{diag}(s) = I_d$$

Every entry still has magnitude $1/\sqrt{d}$, orthogonality remains exact, and the non-negative DC bias vanishes. (**SpinQuant** further generalizes this by optimizing $Q \in O(n)$ on the orthogonal manifold via the Cayley transform.)

### 1.4 Function-Preserving Outlier Stress Test via $GL(n, \mathbb{R})$
Compact MLPs trained briefly on image benchmarks rarely exhibit the massive emergent outlier channels typical of multi-billion-parameter LLMs. To test LLM-style channel outliers rigorously without altering the trained FP32 function, we apply an invertible diagonal transformation $D = \operatorname{diag}(d) \in GL(512, \mathbb{R})$ at the `fc1 -> fc2` hidden interface ($4$ channels scaled by $\alpha$, $4$ channels scaled by $1/\alpha$, $504$ channels at $1$):

$$\tilde{h}_1 = h_1 D, \qquad \tilde{W}_2 = W_2 D^{-1} \implies \tilde{h}_1 \tilde{W}_2^\top = h_1 D D^{-1} W_2^\top = h_1 W_2^\top$$

This simultaneously induces $\alpha\times$ activation outliers in $\tilde{h}_1$ and $\alpha\times$ weight-column outliers in $\tilde{W}_2$ while keeping FP32 logits **100% invariant**.

---

## 2. Repository Structure & Reproducible Quickstart

```text
rotate-and-quantize/
├── src/
│   ├── hadamard.py          # Sylvester Hadamard, Block-Hadamard & orthogonality checks
│   ├── quantize.py          # 4-bit signed uniform quantization & relative L2 error
│   ├── sanity_check.py      # Stage 1 CPU checks: Slide 95, O(d) identities & spike sweep
│   ├── model.py             # SmallMLP (784->512->256->10), QuaRot RHT & 6 PTQ modes
│   ├── train.py             # GPU-accelerated FP32 baseline training on Fashion-MNIST
│   ├── evaluate.py          # Full test-set PTQ evaluation & GL(512) outlier stress sweep
│   └── plot_results.py      # High-resolution (dpi=200) figure generation
├── results/
│   ├── checkpoints/         # Frozen FP32 weights (.pt) & sample distributions (.npz)
│   ├── figures/             # Publication/slide PNG plots (dpi=200)
│   └── tables/              # Logged CSV and Markdown metric tables
└── requirements.txt         # Minimal Python dependencies
```

Run the entire pipeline end-to-end in four commands:

```powershell
# 1. Stage 1 CPU numerical verification & synthetic outlier sweep
.\.venv\Scripts\python.exe src/sanity_check.py

# 2. Train FP32 SmallMLP baseline on Fashion-MNIST (CUDA GPU)
.\.venv\Scripts\python.exe src/train.py

# 3. Evaluate 4-bit PTQ setups & LLM-style outlier stress sweep (CUDA GPU)
.\.venv\Scripts\python.exe src/evaluate.py

# 4. Generate all high-resolution PNG figures in results/figures/
.\.venv\Scripts\python.exe src/plot_results.py
```

---

## 3. Empirical Results

### 3.1 Stage 1: CPU Numerical Sanity Checks (`src/sanity_check.py`)

- **Exact Lecture Slide 95 Reproduction (`d = 64`, `default_rng(5)`):**
  - **Before rotation (`x`):** $\max(|x|) = 40.00$, 4-bit relative L2 error $= \mathbf{0.164}$.
  - **After rotation (`Hx`):** $\max(|Hx|) = 10.29$ (`3.89x` lower), 4-bit relative L2 error $= \mathbf{0.074}$ (`2.22x` lower).
- **$O(d)$ & `RMSNorm` Identities (`d` $\in \{64, 256, 512, 784\}$):**
  - Frobenius orthogonality error $\|Q^\top Q - I\|_F \le 2.84 \times 10^{-15}$ (`CPU fp64`) and $\le 1.56 \times 10^{-6}$ (`CUDA fp32`), with $\det Q = +1$.
  - Linear invariance $\|Wx - (WQ^\top)(Qx)\|_2 \le 3.10 \times 10^{-14}$ and `RMSNorm` commutativity error $\le 1.62 \times 10^{-14}$.
- **Synthetic Outlier Sweep on $y = Wx$ (`d = 256`, from `results/tables/stage1_sanity_check.md`):**

| Spike | `max(|x|)` Raw → Rot | Zeroed Coords Raw → Rot | `W` Rel Err Raw → Rot | `Wx` (`W4`) Err Raw → Rot | `Wx` (`W4A4`) Err Raw → Rot |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `2.91 → 2.40` | `16.41% → 14.45%` | `0.2059 → 0.1714` | `0.2221 → 0.1920` | `0.2654 → 0.2256` |
| `10` | `10.00 → 3.07` | `55.08% → 14.45%` | `0.4030 → 0.1831` | `0.4484 → 0.1979` | `0.5551 → 0.2330` |
| `25` | `25.00 → 4.62` | `94.14% → 10.55%` | `0.7947 → 0.1885` | `0.9497 → 0.1999` | `1.0040 → 0.2212` |
| `50` | `50.00 → 7.20` | `99.22% → 10.94%` | `0.7127 → 0.1819` | `0.9908 → 0.2510` | `1.0000 → 0.2620` |
| `100` | `100.00 → 12.36` | `99.22% → 5.08%` | `0.4619 → 0.1633` | `0.9909 → 0.3275` | `1.0000 → 0.3386` |

> Without rotation, a spike of $\ge 50$ forces **99.22%** (`254 / 256`) of quantized activation coordinates to `0`, destroying 100% of the matrix-vector product (`1.0000` relative error). Hadamard rotation keeps zeroed entries at `5–14%` and preserves signal fidelity.

---

### 3.2 Stage 2 & 3: `SmallMLP` 4-Bit PTQ on `Fashion-MNIST` (`src/evaluate.py`)

A 3-layer `SmallMLP` (`784 -> 512 -> 256 -> 10`) was trained for `12` epochs on **NVIDIA GeForce RTX 4050 (`cuda`)**, reaching **`89.91%` FP32 Test Accuracy** across `10,000` test images (`fc1` uses block-diagonal $I_{49} \otimes Q_{16}$ since $784 = 49 \times 16$; `fc2` and `fc3` use full power-of-two `RHT-512` and `RHT-256`).

- **Exact Pre-Quantization Invariance on Trained Checkpoint:**
  - `FP32` vs. `FP32 Rotated`: $\max |\Delta \text{logits}| = 1.14 \times 10^{-5}$, Test Accuracy = **`89.91%`**.
  - `FP32 (alpha=1)` vs. `FP32 (alpha=20)`: $\max |\Delta \text{logits}| = 3.81 \times 10^{-6}$, Test Accuracy = **`89.91%`**.

#### End-to-End 5-Configuration Comparison (`results/tables/model_comparison.md`)

| Scenario | Method | Test Acc (%) | Acc Drop (%) | Logit MSE | Logit Cosine Sim |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Natural ($\alpha = 1$)** | `FP32 Baseline` | `89.91%` | `0.00%` | `0.0000` | `1.0000` |
| **Natural ($\alpha = 1$)** | `W4 (No Rotation)` | `89.41%` | `0.50%` | `0.3402` | `0.9979` |
| **Natural ($\alpha = 1$)** | `W4 + Hadamard` | `89.13%` | `0.78%` | `0.6644` | `0.9965` |
| **Natural ($\alpha = 1$)** | `W4A4 (No Rotation)` | `89.52%` | `0.39%` | `0.7104` | `0.9969` |
| **Natural ($\alpha = 1$)** | `W4A4 + Hadamard` | `88.59%` | `1.32%` | `1.0851` | `0.9946` |
| **Outlier ($\alpha = 10$)** | `FP32 Baseline` | `89.91%` | `0.00%` | `0.0000` | `1.0000` |
| **Outlier ($\alpha = 10$)** | `W4 (No Rotation)` | `58.65%` | `31.26%` | `53.8643` | `0.8094` |
| **Outlier ($\alpha = 10$)** | **`W4 + Hadamard`** | **`88.87%`** | **`1.04%`** | **`0.6933`** | **`0.9959`** |
| **Outlier ($\alpha = 10$)** | `W4A4 (No Rotation)` | `55.47%` | `34.44%` | `54.6033` | `0.7714` |
| **Outlier ($\alpha = 10$)** | **`W4A4 + Hadamard`** | **`88.35%`** | **`1.56%`** | **`1.2284`** | **`0.9933`** |

#### Outlier Channel Stress Sweep (`results/tables/outlier_stress_sweep.md`)

| Outlier Scale $\alpha$ | `FP32` | `W4` (No Rot) | `W4 + Hadamard` | `W4A4` (No Rot) | `W4A4 + Hadamard` | `fc2` W Err (Raw → Rot) | `fc2` Act Err (Raw → Rot) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `89.91%` | `89.41%` | `89.13%` | `89.52%` | `88.59%` | `0.2517 → 0.2018` | `0.1357 → 0.1343` |
| `2` | `89.91%` | `89.62%` | `89.03%` | `89.61%` | `88.64%` | `0.2943 → 0.1990` | `0.1379 → 0.1349` |
| `5` | `89.91%` | `88.67%` | **`89.02%`** | `88.10%` | **`88.69%`** | `0.6546 → 0.1875` | `0.2036 → 0.1342` |
| `10` | `89.91%` | `58.65%` | **`88.87%`** | `55.47%` | **`88.35%`** | `0.7052 → 0.1901` | `0.3161 → 0.1248` |
| `20` | `89.91%` | `12.80%` | **`88.22%`** | `11.64%` | **`86.97%`** | `0.4922 → 0.1860` | `0.3472 → 0.1030` |

**Full vs. Block-Diagonal Mixing (`results/tables/per_layer_quant_metrics.md`):**
- On full power-of-two hidden layers (`fc2` with `RHT-512` and `fc3` with `RHT-256`), Hadamard rotation consistently lowers weight error even at $\alpha = 1$ (`0.2517 -> 0.2018` on `fc2`, `0.1496 -> 0.1379` on `fc3`) and slashes $\alpha = 10$ error by **`3.71x`** on weights (`0.7052 -> 0.1901`) and **`2.53x`** on activations (`0.3161 -> 0.1248`).
- Conversely, on the `784`-dim image input layer (`fc1`), $I_{49} \otimes Q_{16}$ only mixes within local $16$-pixel segments (`1/4` damping factor) across images with uniform standardized borders, slightly raising local quantization error (`0.3923 -> 0.5670` on `fc1` weights) when no input pixel outliers exist—explaining the tiny `~0.3–0.9%` gap at $\alpha = 1$ and underscoring why power-of-two hidden widths ($d = 512, 256$) are ideal for Hadamard quantization.

---

## 4. Visual Analysis

### 4.1 Outlier Spreading Before vs. After Hadamard Rotation
![Outlier Spreading Histogram](results/figures/outlier_spreading_hist.png)

At $\alpha = 10$, `RHT-512` compresses peak hidden activation magnitude from `63.22` down to `9.63` (`6.6x` reduction on the sample batch; `11.02` across all `10,000` images) and compresses `fc2` weight peaks from `1.51` down to `0.26` (`5.8x` reduction), reshaping heavy outlier tails into compact bell-shaped distributions well-suited to a 16-level uniform grid.

### 4.2 Per-Layer Quantization Error & Downstream Test Accuracy
![Per-Layer Error and Test Accuracy Comparison](results/figures/quant_error_accuracy_bar.png)

While all 4-bit methods match `FP32` within `~1%` on the outlier-free MLP ($\alpha = 1$), introducing realistic channel outliers ($\alpha = 10$) causes unrotated `W4` and `W4A4` to lose `31.26%` and `34.44%` accuracy (`Logit MSE > 53`), whereas `W4 + Hadamard` (`88.87%`) and `W4A4 + Hadamard` (`88.35%`) retain near-FP32 performance (`Cosine Similarity > 0.993`).

### 4.3 Robustness Under Increasing Outlier Strength ($\alpha \in \{1, 2, 5, 10, 20\}$)
![Outlier Stress Curve](results/figures/outlier_stress_curve.png)

As $\alpha$ increases to `20`, unrotated `W4` (`12.80%`) and `W4A4` (`11.64%`) collapse to near-random guessing (`10%` on 10 classes), while `W4 + Hadamard` (`88.22%`) and `W4A4 + Hadamard` (`86.97%`) rescue **`+75.4%` and `+75.3%` test accuracy**, respectively, keeping `fc2` weight and activation relative errors flat below `0.20` and `0.14`.

---

## 5. References
1. S. Ashkboos et al., *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*, NeurIPS 2024.
2. Z. Liu et al., *SpinQuant: LLM Quantization with Learned Rotations*, arXiv:2405.16406, 2024.
3. Course Lecture Slides: *Linear Groups in Deep Learning and AI* (Session 2, Parts 7 & 8).
