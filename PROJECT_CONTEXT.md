# Project Context: Rotate and Quantize (4-Bit Neural Network Quantization with Hadamard Rotations)

## 1. Academic Origin & Objective
- **Course Lecture:** *Linear Groups in Deep Learning and AI* (Session 2 — Part 7: Large Language Models & Part 8: Mini-projects).
- **Selected Mini-Project:** **Rotate and quantize** (groups of 2–3 students).
- **Core Task:** Quantize the weights (and optionally activations) of a small neural network to 4 bits both **without** and **with** an orthogonal Hadamard rotation, then measure and compare the quantization errors and downstream accuracy.

## 2. Mathematical Foundations (From Lecture Slides)
1. **Orthogonal Group $O(n)$:**
   - Matrices $Q \in \mathbb{R}^{n \times n}$ satisfying $Q^\top Q = I$, hence $Q^{-1} = Q^\top$, $\det Q = \pm 1$.
   - Orthogonal transformations preserve vector lengths ($\|Qx\| = \|x\|$) and inner products/angles ($(Qx)^\top(Qy) = x^\top y$).
2. **Function Invariance under Rotation:**
   - Rotating activations by $Q$ and weights by $Q^\top$ leaves linear layers mathematically identical before rounding:
     $$Wx = (W Q^\top)(Q x)$$
   - Normalization layers such as RMSNorm commute with orthogonal rotations: $\text{RMSNorm}(Qx) = Q\,\text{RMSNorm}(x)$.
3. **Hadamard Orthogonal Matrices ($H_d / \sqrt{d}$):**
   - A normalized Hadamard matrix $Q = H_d / \sqrt{d}$ (for dimensions $d = 2^k$) is orthogonal ($Q^\top Q = I$) and has entries of uniform magnitude $1 / \sqrt{d}$.
   - Unlike permutation matrices (which only reorder entries), $H_d / \sqrt{d}$ mixes all coordinates evenly, spreading extreme outlier values across the entire vector.
   - This is the core mechanism behind **QuaRot** (Ashkboos et al., 2024) and learned orthogonal rotations in **SpinQuant** (Liu et al., 2024).
4. **4-Bit Uniform Quantization & The Outlier Problem:**
   - 4-bit signed integer quantization provides 16 discrete levels in $[-8, 7]$ with scale $s = \max(|v|) / 7$:
     $$\text{quant4}(v) = \text{clip}\left(\text{round}\left(\frac{v}{s}\right), -8, 7\right) \cdot s$$
   - A few huge outliers stretch the quantization step size $s$, causing normal values to round heavily toward zero and inflating relative error $\|v - \text{quant4}(v)\|_2 / \|v\|_2$.
   - Rotating by $H_d / \sqrt{d}$ lowers $\max(|v|)$ significantly without changing the exact matrix product, often cutting relative 4-bit quantization error in half or better.

## 3. Experimental Roadmap
### Stage 1: Numerical Sanity Check (NumPy / SciPy)
- Reproduce and extend the lecture's 64-dim vector outlier experiment:
  - Verify $Q^\top Q = I$ for $Q = H_d / \sqrt{d}$.
  - Verify exact invariance $\|Wx - (WQ^\top)(Qx)\| \approx 0$ before rounding.
  - Measure peak magnitude $\max(|v|)$ and relative L2 error before and after Hadamard rotation across synthetic outlier scenarios.

### Stage 2: Small Neural Network Experiment (PyTorch)
- Train a clean, compact MLP (e.g., on MNIST or Fashion-MNIST) whose hidden layer dimensions are powers of 2 (such as `256` or `512`) so Hadamard matrices apply directly without awkward padding.
  - For input/output layers whose dimension is not a power of 2 (e.g., `784` on MNIST), either pad/project cleanly or apply block-diagonal Hadamard transforms on power-of-2 blocks and clearly document the choice.
- Compare three setups on the test set:
  1. **FP32 baseline** (unquantized trained model).
  2. **4-bit quantization without rotation** (weight-only, and weight + activation).
  3. **4-bit quantization with Hadamard rotation** (rotating weights as $W Q^\top$ and activations as $Q x$, then quantizing to 4 bits).
- Optionally include a stress test with injected/heavy outliers or inspect a small pretrained Transformer linear layer to demonstrate realistic LLM-style outliers.

### Stage 3: Metrics & Visualizations
- **Metrics to log and save in `results/tables/`:**
  - Peak magnitude $\max(|v|)$ before vs. after rotation.
  - Per-layer relative L2 quantization error of weights and activations.
  - Output MSE / cosine similarity vs. FP32 model.
  - Test accuracy (%) and accuracy drop compared to FP32.
- **Figures to save in `results/figures/`:**
  - Histogram (log-scale count) showing outlier spreading before (`x`, `W`) and after Hadamard rotation (`Hx`, `WH^T`).
  - Bar chart comparing 4-bit quantization error and test accuracy with vs. without rotation.

## 4. Directory Structure
```text
rotate-and-quantize/
├── GEMINI.md                     # Always-on workspace rules for Antigravity IDE
├── PROJECT_CONTEXT.md            # This project specification
├── requirements.txt              # Minimal Python dependencies
├── .agents/
│   └── skills/                   # Task-specific agent skills
├── src/
│   ├── hadamard.py               # Normalized Hadamard & block-diagonal rotation helpers
│   ├── quantize.py               # 4-bit quantization and relative error utilities
│   ├── model.py                  # Small MLP with power-of-2 hidden layers
│   ├── train.py                  # Training loop (GPU-accelerated) & checkpoint saving
│   ├── evaluate.py               # Compare FP32 vs 4-bit vs Hadamard + 4-bit
│   └── plot_results.py           # Generate clean figures for report and slides
├── notebooks/                    # Optional Colab/Jupyter notebooks for interactive runs
└── results/
    ├── checkpoints/              # Saved model weights (.pt)
    ├── figures/                  # High-res PNG plots
    └── tables/                   # CSV / Markdown metric summaries
```

## 5. Coding Style & Engineering Guidelines
- **Natural, readable code:** Write clear, idiomatic Python and PyTorch that reads like a well-crafted research script. Avoid over-engineering (no unnecessary abstract base classes, factories, registries, deeply nested configs, or overly clever one-liners).
- **Single-responsibility files:** Keep each script short, direct, and easy to run from the command line.
- **Reproducibility:** Set fixed random seeds (`random`, `numpy`, `torch`) at the top of experiment entry points.
- **Clarity over cleverness:** Use descriptive variable names (`W_rot`, `x_rot`, `rel_err`) and short comments where the math step matters.

## 6. GPU Optimization Guidelines
- Use `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` consistently across all PyTorch modules.
- **Encourage GPU usage for:**
  - Training the neural network (`train.py`).
  - Running batched test-set evaluation and activation collection (`evaluate.py`).
  - Batched Hadamard matrix multiplications and quantization sweeps over large weight matrices or pretrained Transformer layers.
- **Keep on CPU:**
  - Quick NumPy/SciPy numerical verification checks (`d = 64` sanity tests) and Matplotlib plotting.
- Always wrap inference, quantization, and evaluation loops in `with torch.no_grad():` to keep memory usage low and execution fast.
