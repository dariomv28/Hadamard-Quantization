"""Generate high-resolution (dpi=200) report and slide figures from logged Phase 4 results."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COLOR_RAW = "#d95f02"       # Coral-orange: 4-bit without rotation
COLOR_ROT = "#1b9e77"       # Teal-green: 4-bit with Hadamard rotation
COLOR_FP32 = "#2b2d42"      # Dark slate: FP32 exact baseline
COLOR_NAT = "#577590"       # Muted blue-slate: Natural model (alpha=1)
COLOR_STRESS = "#1d3557"    # Deep navy: Outlier stress model (alpha=10)
COLOR_W4_RAW = "#e76f51"
COLOR_W4_ROT = "#2a9d8f"
COLOR_W4A4_RAW = "#c1121f"
COLOR_W4A4_ROT = "#0077b6"


def configure_plot_style() -> None:
    """Apply clean, consistent Matplotlib styling for academic reports and slides."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_outlier_spreading(npz_path: Path, out_path: Path) -> None:
    """Figure 1: Side-by-side log-scale histograms before vs. after Hadamard rotation."""
    with np.load(npz_path) as data:
        h1_raw = data["h1_raw_a10"]
        h1_rot = data["h1_rot_a10"]
        w2_raw = data["w2_raw_a10"]
        w2_rot = data["w2_rot_a10"]
        h1_err_raw = float(data["h1_err_raw_a10"])
        h1_err_rot = float(data["h1_err_rot_a10"])
        w2_err_raw = float(data["w2_err_raw_a10"])
        w2_err_rot = float(data["w2_err_rot_a10"])
        alpha = float(data["stress_alpha"])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), sharey="row")
    fig.suptitle(
        f"Outlier Spreading via Orthogonal Hadamard Rotation Q_512 in O(512) (Layer fc2, alpha = {int(alpha)})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Row 1: Hidden activations h1 vs. Q_512 h1 (shared symmetric X-axis)
    h_peak_raw = float(np.max(np.abs(h1_raw)))
    h_peak_rot = float(np.max(np.abs(h1_rot)))
    h_lim = h_peak_raw * 1.08
    h_bins = np.linspace(-h_peak_raw * 1.04, h_peak_raw * 1.04, 105)

    ax = axes[0, 0]
    ax.hist(h1_raw, bins=h_bins, color=COLOR_RAW, alpha=0.82, edgecolor="none")
    ax.axvline(h_peak_raw, color="#9b2226", linestyle="--", linewidth=1.6, label=f"+max(|h1|) = {h_peak_raw:.2f}")
    ax.set_yscale("log")
    ax.set_xlim(-h_lim, h_lim)
    ax.set_title("Hidden Activations h1 — Before Rotation")
    ax.set_xlabel("Activation Value")
    ax.set_ylabel("Count (log scale)")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.92,
        f"max(|h1|) = {h_peak_raw:.2f}\n4-bit Rel L2 Err = {h1_err_raw:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": COLOR_RAW, "alpha": 0.92},
    )

    ax = axes[0, 1]
    ax.hist(h1_rot, bins=h_bins, color=COLOR_ROT, alpha=0.85, edgecolor="none")
    ax.axvline(h_peak_rot, color="#0b5d46", linestyle="--", linewidth=1.6, label=f"+/-max(|Q h1|) = {h_peak_rot:.2f}")
    ax.axvline(-h_peak_rot, color="#0b5d46", linestyle="--", linewidth=1.6)
    ax.set_yscale("log")
    ax.set_xlim(-h_lim, h_lim)
    ax.set_title("Hidden Activations Q_512 h1 — After Hadamard Rotation")
    ax.set_xlabel("Rotated Activation Value")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.92,
        f"max(|Q h1|) = {h_peak_rot:.2f} ({h_peak_raw / h_peak_rot:.1f}x lower)\n"
        f"4-bit Rel L2 Err = {h1_err_rot:.3f} ({h1_err_raw / h1_err_rot:.1f}x lower)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": COLOR_ROT, "alpha": 0.92},
    )

    # Row 2: Layer fc2 weights W2 vs. W2 Q_512^T (shared symmetric X-axis)
    w_peak_raw = float(np.max(np.abs(w2_raw)))
    w_peak_rot = float(np.max(np.abs(w2_rot)))
    w_lim = w_peak_raw * 1.08
    w_bins = np.linspace(-w_peak_raw * 1.04, w_peak_raw * 1.04, 105)

    ax = axes[1, 0]
    ax.hist(w2_raw, bins=w_bins, color=COLOR_RAW, alpha=0.82, edgecolor="none")
    ax.axvline(w_peak_raw, color="#9b2226", linestyle="--", linewidth=1.6, label=f"+/-max(|W2|) = {w_peak_raw:.2f}")
    ax.axvline(-w_peak_raw, color="#9b2226", linestyle="--", linewidth=1.6)
    ax.set_yscale("log")
    ax.set_xlim(-w_lim, w_lim)
    ax.set_title("Layer fc2 Weights W2 — Before Rotation")
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Count (log scale)")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.92,
        f"max(|W2|) = {w_peak_raw:.2f}\n4-bit Rel L2 Err = {w2_err_raw:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": COLOR_RAW, "alpha": 0.92},
    )

    ax = axes[1, 1]
    ax.hist(w2_rot, bins=w_bins, color=COLOR_ROT, alpha=0.85, edgecolor="none")
    ax.axvline(w_peak_rot, color="#0b5d46", linestyle="--", linewidth=1.6, label=f"+/-max(|W2 Q^T|) = {w_peak_rot:.2f}")
    ax.axvline(-w_peak_rot, color="#0b5d46", linestyle="--", linewidth=1.6)
    ax.set_yscale("log")
    ax.set_xlim(-w_lim, w_lim)
    ax.set_title("Layer fc2 Weights W2 Q_512^T — After Hadamard Rotation")
    ax.set_xlabel("Rotated Weight Value")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.97,
        0.92,
        f"max(|W2 Q^T|) = {w_peak_rot:.2f} ({w_peak_raw / w_peak_rot:.1f}x lower)\n"
        f"4-bit Rel L2 Err = {w2_err_rot:.3f} ({w2_err_raw / w2_err_rot:.1f}x lower)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": COLOR_ROT, "alpha": 0.92},
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_error_and_accuracy_bars(
    per_layer_csv: Path,
    comparison_csv: Path,
    out_path: Path,
) -> None:
    """Figure 2: Per-layer 4-bit relative L2 error and downstream test accuracy bar charts."""
    layer_df = pd.read_csv(per_layer_csv)
    comp_df = pd.read_csv(comparison_csv)

    sub_layer = layer_df[np.isclose(layer_df["alpha"], 10.0)].set_index("layer")
    categories = [
        "fc1 W\n(Block-16)",
        "fc1 Act\n(Block-16)",
        "fc2 W\n(RHT-512)",
        "fc2 Act\n(RHT-512)",
        "fc3 W\n(RHT-256)",
        "fc3 Act\n(RHT-256)",
    ]
    raw_errs = [
        float(sub_layer.loc["fc1", "w_rel_err_raw"]),
        float(sub_layer.loc["fc1", "act_rel_err_raw"]),
        float(sub_layer.loc["fc2", "w_rel_err_raw"]),
        float(sub_layer.loc["fc2", "act_rel_err_raw"]),
        float(sub_layer.loc["fc3", "w_rel_err_raw"]),
        float(sub_layer.loc["fc3", "act_rel_err_raw"]),
    ]
    rot_errs = [
        float(sub_layer.loc["fc1", "w_rel_err_rot"]),
        float(sub_layer.loc["fc1", "act_rel_err_rot"]),
        float(sub_layer.loc["fc2", "w_rel_err_rot"]),
        float(sub_layer.loc["fc2", "act_rel_err_rot"]),
        float(sub_layer.loc["fc3", "w_rel_err_rot"]),
        float(sub_layer.loc["fc3", "act_rel_err_rot"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))

    # Left subplot: Per-layer relative L2 quantization error at alpha = 10
    x1 = np.arange(len(categories))
    width = 0.36
    ax1.axvspan(1.52, 3.48, color="#e9f5f2", alpha=0.75, zorder=0, label="Outlier Interface (fc2)")
    bars_raw = ax1.bar(x1 - width / 2, raw_errs, width, label="Without Rotation", color=COLOR_RAW, zorder=3)
    bars_rot = ax1.bar(x1 + width / 2, rot_errs, width, label="With Hadamard O(d)", color=COLOR_ROT, zorder=3)
    ax1.bar_label(bars_raw, fmt="%.3f", padding=3, fontsize=8.3)
    ax1.bar_label(bars_rot, fmt="%.3f", padding=3, fontsize=8.3)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(categories)
    ax1.set_ylim(0, max(raw_errs + rot_errs) * 1.22)
    ax1.set_ylabel("4-Bit Relative L2 Error  ||v - quant4(v)|| / ||v||")
    ax1.set_title("Per-Layer 4-Bit Quantization Error (alpha = 10)")
    ax1.legend(loc="upper right", frameon=True)

    # Right subplot: End-to-end Test Accuracy across 5 configurations (alpha=1 vs alpha=10)
    mode_order = ["fp32", "w4", "w4_hadamard", "w4a4", "w4a4_hadamard"]
    mode_labels = [
        "FP32\nBaseline",
        "W4\n(No Rot)",
        "W4 +\nHadamard",
        "W4A4\n(No Rot)",
        "W4A4 +\nHadamard",
    ]
    c_a1 = comp_df[np.isclose(comp_df["alpha"], 1.0)].set_index("mode")
    c_a10 = comp_df[np.isclose(comp_df["alpha"], 10.0)].set_index("mode")
    acc_a1 = [float(c_a1.loc[m, "test_acc_pct"]) for m in mode_order]
    acc_a10 = [float(c_a10.loc[m, "test_acc_pct"]) for m in mode_order]
    fp32_ref = acc_a1[0]

    x2 = np.arange(len(mode_order))
    b_a1 = ax2.bar(x2 - width / 2, acc_a1, width, label="Natural Model (alpha = 1)", color=COLOR_NAT, zorder=3)
    b_a10 = ax2.bar(
        x2 + width / 2, acc_a10, width, label="Outlier Channel (alpha = 10)", color=COLOR_STRESS, zorder=3
    )
    ax2.axhline(fp32_ref, color=COLOR_FP32, linestyle="--", linewidth=1.3, alpha=0.8, zorder=2)
    ax2.bar_label(b_a1, fmt="%.1f%%", padding=3, fontsize=8.3)
    ax2.bar_label(b_a10, fmt="%.1f%%", padding=3, fontsize=8.3)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mode_labels)
    ax2.set_ylim(0, 104)
    ax2.set_ylabel("Fashion-MNIST Test Accuracy (%)")
    ax2.set_title("Downstream Test Accuracy Across PTQ Setups (10,000 Images)")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_outlier_stress_curve(sweep_csv: Path, out_path: Path) -> None:
    """Figure 3: Accuracy and fc2 quantization error curves across outlier strength alpha = 1..20."""
    df = pd.read_csv(sweep_csv)
    alphas = sorted(df["alpha"].unique())

    def series_for(mode: str, col: str) -> list[float]:
        sub = df[df["mode"] == mode].sort_values("alpha")
        return [float(v) for v in sub[col].tolist()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.3))

    # Left panel: Test Accuracy vs. alpha
    ax1.plot(
        alphas,
        series_for("fp32", "test_acc_pct"),
        linestyle="--",
        linewidth=2.0,
        color=COLOR_FP32,
        label="FP32 Baseline (Exact Invariant)",
    )
    ax1.plot(
        alphas,
        series_for("w4_hadamard", "test_acc_pct"),
        marker="s",
        linewidth=2.3,
        color=COLOR_W4_ROT,
        label="W4 + Hadamard",
    )
    ax1.plot(
        alphas,
        series_for("w4a4_hadamard", "test_acc_pct"),
        marker="D",
        linewidth=2.3,
        color=COLOR_W4A4_ROT,
        label="W4A4 + Hadamard (QuaRot)",
    )
    ax1.plot(
        alphas,
        series_for("w4", "test_acc_pct"),
        marker="o",
        linewidth=2.0,
        color=COLOR_W4_RAW,
        label="W4 (No Rotation)",
    )
    ax1.plot(
        alphas,
        series_for("w4a4", "test_acc_pct"),
        marker="^",
        linestyle="-.",
        linewidth=2.0,
        color=COLOR_W4A4_RAW,
        label="W4A4 (No Rotation)",
    )

    acc_rot_20 = series_for("w4a4_hadamard", "test_acc_pct")[-1]
    acc_raw_20 = series_for("w4a4", "test_acc_pct")[-1]
    ax1.annotate(
        f"+{acc_rot_20 - acc_raw_20:.1f}% accuracy rescue\nat alpha = 20",
        xy=(20, acc_rot_20),
        xytext=(12.2, 68.0),
        fontsize=9.2,
        fontweight="bold",
        color=COLOR_W4A4_ROT,
        arrowprops={"arrowstyle": "->", "color": COLOR_W4A4_ROT, "lw": 1.4},
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLOR_W4A4_ROT, "alpha": 0.9},
    )

    ax1.set_xticks(alphas)
    ax1.set_ylim(5, 96)
    ax1.set_xlabel("Channel Outlier Scaling Factor alpha in GL(512, R)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("4-Bit PTQ Accuracy Robustness vs. Outlier Strength")
    ax1.legend(loc="lower left", frameon=True)

    # Right panel: fc2 Weight & Activation Relative L2 Error vs. alpha
    ax2.plot(
        alphas,
        series_for("w4a4", "fc2_w_rel_err"),
        marker="o",
        linewidth=2.1,
        color=COLOR_W4_RAW,
        label="fc2 Weight Error — No Rotation",
    )
    ax2.plot(
        alphas,
        series_for("w4a4_hadamard", "fc2_w_rel_err"),
        marker="s",
        linewidth=2.3,
        color=COLOR_W4_ROT,
        label="fc2 Weight Error — Hadamard RHT-512",
    )
    ax2.plot(
        alphas,
        series_for("w4a4", "fc2_act_rel_err"),
        marker="^",
        linestyle="-.",
        linewidth=2.1,
        color=COLOR_W4A4_RAW,
        label="fc2 Activation Error — No Rotation",
    )
    ax2.plot(
        alphas,
        series_for("w4a4_hadamard", "fc2_act_rel_err"),
        marker="D",
        linestyle="--",
        linewidth=2.3,
        color=COLOR_W4A4_ROT,
        label="fc2 Activation Error — Hadamard RHT-512",
    )

    ax2.set_xticks(alphas)
    ax2.set_ylim(0, 0.98)
    ax2.set_xlabel("Channel Outlier Scaling Factor alpha in GL(512, R)")
    ax2.set_ylabel("4-Bit Relative L2 Quantization Error")
    ax2.set_title("Layer fc2 Weight & Activation Error vs. Outlier Strength")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure_plot_style()

    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    npz_path = PROJECT_ROOT / "results" / "checkpoints" / "sample_distributions.npz"

    fig1_path = figures_dir / "outlier_spreading_hist.png"
    fig2_path = figures_dir / "quant_error_accuracy_bar.png"
    fig3_path = figures_dir / "outlier_stress_curve.png"

    print("=" * 76)
    print("Generating High-Resolution Experiment Figures (dpi = 200)")
    print("=" * 76)

    plot_outlier_spreading(npz_path, fig1_path)
    print(f"  [1/3] Saved {fig1_path}")

    plot_error_and_accuracy_bars(
        tables_dir / "per_layer_quant_metrics.csv",
        tables_dir / "model_comparison.csv",
        fig2_path,
    )
    print(f"  [2/3] Saved {fig2_path}")

    plot_outlier_stress_curve(tables_dir / "outlier_stress_sweep.csv", fig3_path)
    print(f"  [3/3] Saved {fig3_path}")
    print("\nALL PHASE 5 FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
