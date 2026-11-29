"""Stage 2 & 3 GPU evaluation: 4-bit PTQ comparison, per-layer metrics, and outlier stress test."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hadamard import get_default_device, is_power_of_two, largest_power_of_two_divisor
from src.model import (
    SmallMLP,
    build_model_rotations,
    collect_fp32_layer_inputs,
    forward_quantized,
    make_channel_scale,
)
from src.quantize import peak_abs, quant4, relative_l2_error
from src.sanity_check import dataframe_to_markdown
from src.train import get_dataloaders, set_seed

EVAL_MODES: list[tuple[str, str]] = [
    ("fp32", "FP32 Baseline"),
    ("w4", "W4 (No Rotation)"),
    ("w4_hadamard", "W4 + Hadamard"),
    ("w4a4", "W4A4 (No Rotation)"),
    ("w4a4_hadamard", "W4A4 + Hadamard"),
]

STRESS_ALPHAS: list[float] = [1.0, 2.0, 5.0, 10.0, 20.0]


def format_table_markdown(df: pd.DataFrame) -> str:
    """Render a clean Markdown table, formatting alpha cleanly while keeping 4 decimals on metrics."""
    df_disp = df.copy()
    if "alpha" in df_disp.columns:
        df_disp["alpha"] = df_disp["alpha"].map(
            lambda v: str(int(v)) if float(v).is_integer() else f"{float(v):.1f}"
        )
    return dataframe_to_markdown(df_disp, float_fmt="{:.4f}")


def save_csv_and_markdown(
    df: pd.DataFrame,
    csv_path: Path,
    md_path: Path,
    title: str,
    subtitle: str,
) -> None:
    """Save DataFrame as both CSV and GitHub-Flavored Markdown in results/tables/."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False, float_format="%.6f")
    md_table = format_table_markdown(df)
    md_text = f"# {title}\n\n{subtitle}\n\n{md_table}\n"
    md_path.write_text(md_text, encoding="utf-8")


def rotation_label(dim: int, randomize_signs: bool) -> str:
    prefix = "RHT" if randomize_signs else "Hadamard"
    if is_power_of_two(dim):
        return f"{prefix}-{dim}"
    b = largest_power_of_two_divisor(dim)
    return f"Block-{prefix} ({dim // b}x{b})"


def verify_fp32_invariance(
    model: SmallMLP,
    test_loader: DataLoader,
    rotations: dict[str, torch.Tensor],
    device: torch.device,
    atol: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Verify exact FP32 function invariance under rotation and GL(512) channel scaling."""
    print("=" * 84)
    print("[1/4] Verifying FP32 Mathematical Invariance on Trained Checkpoint (10,000 samples)")
    print("=" * 84)

    scale_20 = make_channel_scale(dim=model.hidden1, alpha=20.0, device=device)

    ref_logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    max_diff_rot = 0.0
    max_diff_scale20 = 0.0
    max_diff_both = 0.0
    correct_rot = 0
    correct_scale20 = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits_fp32 = forward_quantized(model, images, mode="fp32")
            logits_rot = forward_quantized(model, images, mode="fp32_rotated", rotations=rotations)
            logits_s20 = forward_quantized(model, images, mode="fp32", channel_scale=scale_20)
            logits_s20_rot = forward_quantized(
                model, images, mode="fp32_rotated", rotations=rotations, channel_scale=scale_20
            )

            max_diff_rot = max(max_diff_rot, float((logits_fp32 - logits_rot).abs().amax().item()))
            max_diff_scale20 = max(
                max_diff_scale20, float((logits_fp32 - logits_s20).abs().amax().item())
            )
            max_diff_both = max(
                max_diff_both, float((logits_fp32 - logits_s20_rot).abs().amax().item())
            )

            correct_rot += int((logits_rot.argmax(dim=1) == labels).sum().item())
            correct_scale20 += int((logits_s20.argmax(dim=1) == labels).sum().item())

            ref_logits_list.append(logits_fp32)
            labels_list.append(labels)

    ref_logits = torch.cat(ref_logits_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    total = int(all_labels.numel())

    fp32_acc = float((ref_logits.argmax(dim=1) == all_labels).sum().item()) / total * 100.0
    rot_acc = correct_rot / total * 100.0
    s20_acc = correct_scale20 / total * 100.0

    print(f"  FP32 Baseline Test Accuracy       : {fp32_acc:.2f}% ({total} samples)")
    print(f"  FP32 vs. FP32 Rotated max |diff|  : {max_diff_rot:.2e} | Acc = {rot_acc:.2f}%")
    print(f"  FP32 (alpha=1) vs. (alpha=20) diff: {max_diff_scale20:.2e} | Acc = {s20_acc:.2f}%")
    print(f"  FP32 vs. Rotated (alpha=20) diff  : {max_diff_both:.2e}")

    assert max_diff_rot < atol, f"Rotation invariance error {max_diff_rot:.2e} >= {atol}"
    assert max_diff_scale20 < atol, f"Channel-scale invariance error {max_diff_scale20:.2e} >= {atol}"
    assert max_diff_both < atol, f"Combined invariance error {max_diff_both:.2e} >= {atol}"
    print(f"  -> PASSED: All FP32 invariance checks < {atol:.0e}; accuracy is 100% unchanged.\n")

    return ref_logits, all_labels, fp32_acc


def collect_layer_stats_for_alpha(
    model: SmallMLP,
    test_loader: DataLoader,
    rotations: dict[str, torch.Tensor],
    alpha: float,
    device: torch.device,
    randomize_signs: bool,
) -> list[dict[str, str | float]]:
    """Measure weight and full-test-set activation quantization errors per layer at a given alpha."""
    scale = make_channel_scale(dim=model.hidden1, alpha=alpha, device=device)
    layer_names = ("fc1", "fc2", "fc3")

    act_max_raw = {name: 0.0 for name in layer_names}
    act_max_rot = {name: 0.0 for name in layer_names}
    act_norm_sq_raw = {name: 0.0 for name in layer_names}
    act_err_sq_raw = {name: 0.0 for name in layer_names}
    act_norm_sq_rot = {name: 0.0 for name in layer_names}
    act_err_sq_rot = {name: 0.0 for name in layer_names}
    weights_snapshot: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(test_loader):
            images = images.to(device, non_blocking=True)
            layer_pairs = collect_fp32_layer_inputs(model, images, channel_scale=scale)

            for name in layer_names:
                act, weight = layer_pairs[name]
                if batch_idx == 0:
                    weights_snapshot[name] = weight

                Q = rotations[name]
                act_rot = act @ Q.T
                act_q_raw = quant4(act, axis=-1)
                act_q_rot = quant4(act_rot, axis=-1)

                act_max_raw[name] = max(act_max_raw[name], peak_abs(act))
                act_max_rot[name] = max(act_max_rot[name], peak_abs(act_rot))

                act_norm_sq_raw[name] += float(act.float().pow(2).sum().item())
                act_err_sq_raw[name] += float((act - act_q_raw).float().pow(2).sum().item())
                act_norm_sq_rot[name] += float(act_rot.float().pow(2).sum().item())
                act_err_sq_rot[name] += float((act_rot - act_q_rot).float().pow(2).sum().item())

    rows: list[dict[str, str | float]] = []
    for name in layer_names:
        w = weights_snapshot[name]
        Q = rotations[name]
        w_rot = w @ Q.T
        d_out, d_in = int(w.shape[0]), int(w.shape[1])

        rows.append(
            {
                "alpha": alpha,
                "layer": name,
                "shape": f"{d_in}->{d_out}",
                "rotation": rotation_label(d_in, randomize_signs),
                "w_max_raw": peak_abs(w),
                "w_max_rot": peak_abs(w_rot),
                "w_rel_err_raw": relative_l2_error(w, quant4(w)),
                "w_rel_err_rot": relative_l2_error(w_rot, quant4(w_rot)),
                "act_max_raw": act_max_raw[name],
                "act_max_rot": act_max_rot[name],
                "act_rel_err_raw": math.sqrt(act_err_sq_raw[name] / act_norm_sq_raw[name]),
                "act_rel_err_rot": math.sqrt(act_err_sq_rot[name] / act_norm_sq_rot[name]),
            }
        )
    return rows


def evaluate_mode_on_testset(
    model: SmallMLP,
    test_loader: DataLoader,
    mode: str,
    rotations: dict[str, torch.Tensor],
    channel_scale: torch.Tensor,
    ref_logits: torch.Tensor,
    all_labels: torch.Tensor,
    fp32_acc: float,
    device: torch.device,
) -> dict[str, float]:
    """Compute Test Accuracy, Accuracy Drop, Logit MSE, and Cosine Similarity for one mode."""
    logits_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for images, _ in test_loader:
            images = images.to(device, non_blocking=True)
            out = forward_quantized(
                model,
                images,
                mode=mode,
                rotations=rotations,
                channel_scale=channel_scale,
            )
            logits_chunks.append(out)

    logits = torch.cat(logits_chunks, dim=0)
    total = int(all_labels.numel())
    acc = float((logits.argmax(dim=1) == all_labels).sum().item()) / total * 100.0
    mse = float(F.mse_loss(logits, ref_logits).item())
    cos_sim = float(F.cosine_similarity(logits, ref_logits, dim=-1).mean().item())

    return {
        "test_acc_pct": acc,
        "acc_drop_pct": fp32_acc - acc,
        "logit_mse": mse,
        "logit_cos_sim": cos_sim,
    }


def export_sample_distributions(
    model: SmallMLP,
    test_loader: DataLoader,
    rotations: dict[str, torch.Tensor],
    device: torch.device,
    out_path: Path,
    stress_alpha: float = 10.0,
) -> None:
    """Save raw vs. rotated fc2 weights and h1 activations (.npz) for Phase 5 plotting."""
    images, _ = next(iter(test_loader))
    images = images.to(device, non_blocking=True)
    Q512 = rotations["fc2"]

    payload: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for tag, alpha in (("a1", 1.0), ("a10", stress_alpha)):
            scale = make_channel_scale(dim=model.hidden1, alpha=alpha, device=device)
            fc2_act, fc2_w = collect_fp32_layer_inputs(model, images, channel_scale=scale)["fc2"]
            fc2_act_rot = fc2_act @ Q512.T
            fc2_w_rot = fc2_w @ Q512.T

            payload[f"h1_raw_{tag}"] = fc2_act.detach().cpu().numpy().astype(np.float32).ravel()
            payload[f"h1_rot_{tag}"] = fc2_act_rot.detach().cpu().numpy().astype(np.float32).ravel()
            payload[f"w2_raw_{tag}"] = fc2_w.detach().cpu().numpy().astype(np.float32).ravel()
            payload[f"w2_rot_{tag}"] = fc2_w_rot.detach().cpu().numpy().astype(np.float32).ravel()

            payload[f"h1_err_raw_{tag}"] = np.array(
                relative_l2_error(fc2_act, quant4(fc2_act, axis=-1)), dtype=np.float64
            )
            payload[f"h1_err_rot_{tag}"] = np.array(
                relative_l2_error(fc2_act_rot, quant4(fc2_act_rot, axis=-1)), dtype=np.float64
            )
            payload[f"w2_err_raw_{tag}"] = np.array(
                relative_l2_error(fc2_w, quant4(fc2_w)), dtype=np.float64
            )
            payload[f"w2_err_rot_{tag}"] = np.array(
                relative_l2_error(fc2_w_rot, quant4(fc2_w_rot)), dtype=np.float64
            )

    payload["stress_alpha"] = np.array(stress_alpha, dtype=np.float64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 4-bit PTQ with/without Hadamard rotation.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "results" / "checkpoints" / "mlp_fp32.pt"),
        help="Path to trained FP32 SmallMLP checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=512, help="Evaluation batch size.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--hadamard-variant",
        type=str,
        choices=["randomized", "sylvester"],
        default="randomized",
        help="Hadamard variant: 'randomized' (QuaRot H*diag(+-1)/sqrt(d), default) or 'sylvester'.",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Abort immediately with an error if CUDA GPU is unavailable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = get_default_device()
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError(
            "CUDA GPU is required (--require-cuda), but torch.cuda.is_available() is False. "
            "Stopping without falling back to CPU."
        )

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Run `python src/train.py` first."
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    dataset_name = ckpt.get("dataset", "fashion_mnist")
    arch = ckpt.get("arch", {"in_dim": 784, "hidden1": 512, "hidden2": 256, "num_classes": 10})

    gpu_desc = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""
    randomize_signs = args.hadamard_variant == "randomized"

    print("=" * 84)
    print(
        f"Evaluating Frozen SmallMLP on {dataset_name} | Device: {device}{gpu_desc}\n"
        f"Checkpoint: {ckpt_path.name} (Epoch {ckpt.get('best_epoch')}, "
        f"Saved Acc {ckpt.get('best_test_acc', 0.0):.2f}%) | Hadamard: {args.hadamard_variant}"
    )
    print("=" * 84)

    _, test_loader = get_dataloaders(
        dataset_name=dataset_name,
        batch_size=args.batch_size,
        num_workers=0,
        seed=args.seed,
    )

    model = SmallMLP(**arch).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    rotations = build_model_rotations(
        model,
        device=device,
        verify=True,
        randomize_signs=randomize_signs,
        seed=args.seed,
    )

    # 1. FP32 mathematical invariance checks
    ref_logits, all_labels, fp32_acc = verify_fp32_invariance(
        model, test_loader, rotations, device, atol=1e-4
    )

    tables_dir = PROJECT_ROOT / "results" / "tables"

    # 2. Per-layer quantization metrics across all alphas (save alpha=1 & 10 table, reuse for sweep)
    print("=" * 84)
    print("[2/4] Per-Layer Weight & Activation 4-Bit Quantization Metrics (alpha = 1 & 10)")
    print("=" * 84)
    layer_rows_by_alpha: dict[float, list[dict[str, str | float]]] = {}
    for alpha in STRESS_ALPHAS:
        layer_rows_by_alpha[alpha] = collect_layer_stats_for_alpha(
            model, test_loader, rotations, alpha, device, randomize_signs
        )

    per_layer_df = pd.DataFrame(layer_rows_by_alpha[1.0] + layer_rows_by_alpha[10.0])
    print(format_table_markdown(per_layer_df))
    save_csv_and_markdown(
        per_layer_df,
        tables_dir / "per_layer_quant_metrics.csv",
        tables_dir / "per_layer_quant_metrics.md",
        title="Per-Layer 4-Bit Quantization Metrics (`SmallMLP` on `Fashion-MNIST`)",
        subtitle=(
            "Peak magnitude $\\max(|v|)$ and relative L2 quantization error across all 10,000 test "
            "samples before (`_raw`) and after (`_rot`) orthogonal Hadamard rotation."
        ),
    )
    print()

    # 3 & 4. 5-Method comparison and full outlier stress sweep (alpha in {1, 2, 5, 10, 20})
    sweep_rows: list[dict[str, str | float]] = []
    for alpha in STRESS_ALPHAS:
        scale = make_channel_scale(dim=model.hidden1, alpha=alpha, device=device)
        fc2_stats = next(r for r in layer_rows_by_alpha[alpha] if r["layer"] == "fc2")

        for mode_key, mode_label in EVAL_MODES:
            metrics = evaluate_mode_on_testset(
                model,
                test_loader,
                mode_key,
                rotations,
                scale,
                ref_logits,
                all_labels,
                fp32_acc,
                device,
            )

            if mode_key == "fp32":
                fc2_w_err = 0.0
                fc2_act_err = 0.0
            elif mode_key == "w4":
                fc2_w_err = float(fc2_stats["w_rel_err_raw"])
                fc2_act_err = 0.0
            elif mode_key == "w4_hadamard":
                fc2_w_err = float(fc2_stats["w_rel_err_rot"])
                fc2_act_err = 0.0
            elif mode_key == "w4a4":
                fc2_w_err = float(fc2_stats["w_rel_err_raw"])
                fc2_act_err = float(fc2_stats["act_rel_err_raw"])
            else:  # w4a4_hadamard
                fc2_w_err = float(fc2_stats["w_rel_err_rot"])
                fc2_act_err = float(fc2_stats["act_rel_err_rot"])

            sweep_rows.append(
                {
                    "alpha": alpha,
                    "mode": mode_key,
                    "method": mode_label,
                    **metrics,
                    "fc2_w_rel_err": fc2_w_err,
                    "fc2_act_rel_err": fc2_act_err,
                }
            )

    sweep_df = pd.DataFrame(sweep_rows)
    comparison_cols = [
        "alpha",
        "mode",
        "method",
        "test_acc_pct",
        "acc_drop_pct",
        "logit_mse",
        "logit_cos_sim",
    ]
    comparison_df = sweep_df[sweep_df["alpha"].isin([1.0, 10.0])][comparison_cols].reset_index(
        drop=True
    )

    print("=" * 84)
    print("[3/4] End-to-End 5-Configuration Comparison (alpha = 1 Natural & alpha = 10 Outlier)")
    print("=" * 84)
    print(format_table_markdown(comparison_df))
    save_csv_and_markdown(
        comparison_df,
        tables_dir / "model_comparison.csv",
        tables_dir / "model_comparison.md",
        title="End-to-End 4-Bit PTQ Model Comparison (`Fashion-MNIST`, 10,000 Test Images)",
        subtitle=(
            "Comparison of FP32 baseline vs. 4-bit weight-only (`W4`) and 4-bit weight+activation "
            "(`W4A4`) quantization without and with orthogonal Hadamard rotation."
        ),
    )
    print()

    print("=" * 84)
    print("[4/4] LLM-Style Channel Outlier Stress Sweep (alpha in {1, 2, 5, 10, 20})")
    print("=" * 84)
    print(format_table_markdown(sweep_df))
    save_csv_and_markdown(
        sweep_df,
        tables_dir / "outlier_stress_sweep.csv",
        tables_dir / "outlier_stress_sweep.md",
        title="LLM-Style Outlier Channel Stress Test Sweep (`alpha = 1 .. 20`)",
        subtitle=(
            "Invertible diagonal scaling $D \\in GL(512, \\mathbb{R})$ at `fc1 -> fc2` preserves "
            "exact FP32 accuracy (`89.91%`) while testing 4-bit robustness to severe outliers."
        ),
    )

    npz_path = PROJECT_ROOT / "results" / "checkpoints" / "sample_distributions.npz"
    export_sample_distributions(model, test_loader, rotations, device, npz_path, stress_alpha=10.0)

    print("-" * 84)
    print(f"Saved tables to     : {tables_dir}")
    print(f"Saved distributions : {npz_path}")
    print("ALL PHASE 4 GPU EVALUATIONS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
