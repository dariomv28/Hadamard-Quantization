"""Stage 1 CPU numerical sanity checks: Slide 95 reproduction, O(d) identities, and outlier sweep."""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hadamard import get_rotation_matrix, hadamard_numpy, verify_orthogonality
from src.quantize import peak_abs, quant4, relative_l2_error


def set_cpu_seed(seed: int = 42) -> None:
    """Fix Python and NumPy random seeds for deterministic CPU checks."""
    random.seed(seed)
    np.random.seed(seed)


def rmsnorm_numpy(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Parameter-free RMSNorm from Slide 92: x / sqrt(mean(x^2) + eps)."""
    rms = np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
    return x / rms


def dataframe_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Format a pandas DataFrame as a clean GitHub-Flavored Markdown table without tabulate."""
    headers = list(df.columns)
    rows: list[list[str]] = []
    for _, row in df.iterrows():
        formatted_row: list[str] = []
        for col in headers:
            val = row[col]
            if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                formatted_row.append(str(int(val)))
            elif isinstance(val, (float, np.floating)):
                if col == "spike":
                    formatted_row.append(str(int(round(float(val)))))
                else:
                    formatted_row.append(float_fmt.format(float(val)))
            else:
                formatted_row.append(str(val))
        rows.append(formatted_row)

    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
        for i, h in enumerate(headers)
    ]
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(r[i].rjust(widths[i]) for i in range(len(headers))) + " |"
        for r in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def check_slide_95() -> None:
    """Reproduce exact Slide 95 experiment (d = 64, default_rng(5))."""
    print("=" * 76)
    print("[1/3] Lecture Slide 95 Exact Reproduction (d = 64, default_rng(5))")
    print("=" * 76)

    d = 64
    rng = np.random.default_rng(5)
    x = rng.normal(size=d)
    x[[3, 40]] = [40.0, -25.0]

    Q = hadamard_numpy(d)
    hx = Q @ x

    qx = quant4(x)
    qhx = quant4(hx)

    max_x, err_x = peak_abs(x), relative_l2_error(x, qx)
    max_hx, err_hx = peak_abs(hx), relative_l2_error(hx, qhx)

    print(f"  Before rotation (x)  : max(|x|)  = {max_x:6.2f} | 4-bit rel L2 error = {err_x:.3f}")
    print(f"  After rotation  (Hx) : max(|Hx|) = {max_hx:6.2f} | 4-bit rel L2 error = {err_hx:.3f}")
    print(
        f"  Improvement factor   : peak reduced {max_x / max_hx:.2f}x | "
        f"error reduced {err_x / err_hx:.2f}x"
    )

    assert round(max_x, 2) == 40.00, f"Expected 40.00, got {max_x:.2f}"
    assert round(err_x, 3) == 0.164, f"Expected 0.164, got {err_x:.3f}"
    assert round(max_hx, 2) == 10.29, f"Expected 10.29, got {max_hx:.2f}"
    assert round(err_hx, 3) == 0.074, f"Expected 0.074, got {err_hx:.3f}"
    print("  -> PASSED: Matches Slide 95 output (40.0 -> 10.29, 0.164 -> 0.074).\n")


def check_orthogonal_group_properties(atol: float = 1e-5) -> None:
    """Verify O(d) group properties and RMSNorm commutativity across dimensions."""
    print("=" * 76)
    print(f"[2/3] Orthogonal Group O(d) & RMSNorm Identities (atol = {atol:.0e})")
    print("=" * 76)

    rng = np.random.default_rng(42)
    layer_shapes = [(64, 64), (256, 10), (512, 256), (784, 512)]

    for d_in, d_out in layer_shapes:
        Q = get_rotation_matrix(d_in, backend="numpy")
        frob_err = verify_orthogonality(Q, atol=atol)

        sign, logabsdet = np.linalg.slogdet(Q)
        det_err = abs(math.exp(float(logabsdet)) - 1.0)
        assert sign in (-1.0, 1.0) and det_err < atol

        x = rng.normal(size=d_in)
        x[[0, d_in // 2]] = [30.0, -20.0]  # Include spikes to test invariance with outliers
        y = rng.normal(size=d_in)
        W = rng.normal(scale=1.0 / math.sqrt(d_in), size=(d_out, d_in))

        Qx = Q @ x
        Qy = Q @ y
        W_rot = W @ Q.T

        norm_err = abs(float(np.linalg.norm(Qx) - np.linalg.norm(x)))
        dot_err = abs(float((Qx @ Qy) - (x @ y)))
        lin_err = float(np.linalg.norm((W @ x) - (W_rot @ Qx)))
        rms_err = float(np.linalg.norm(rmsnorm_numpy(Qx) - (Q @ rmsnorm_numpy(x))))

        assert norm_err < atol, f"Norm check failed at d={d_in}: {norm_err}"
        assert dot_err < atol, f"Inner-product check failed at d={d_in}: {dot_err}"
        assert lin_err < atol, f"Linear invariance failed at d={d_in}: {lin_err}"
        assert rms_err < atol, f"RMSNorm commutativity failed at d={d_in}: {rms_err}"

        kind = "Full Hadamard" if (d_in & (d_in - 1)) == 0 else "Block-Hadamard (49x16)"
        print(
            f"  d={d_in:3d} ({kind:22s}) | ||Q^TQ-I||_F={frob_err:.2e} | "
            f"det={int(sign):+d} | lin_err={lin_err:.2e} | rms_err={rms_err:.2e}"
        )

    print("  -> PASSED: All O(d) and RMSNorm identities hold within tolerance.\n")


def run_synthetic_outlier_sweep() -> pd.DataFrame:
    """Sweep synthetic outlier amplitude on y = Wx (d = 256) and save CSV/MD tables."""
    print("=" * 76)
    print("[3/3] Synthetic Outlier Strength Sweep on y = Wx (d = 256)")
    print("=" * 76)

    d = 256
    rng = np.random.default_rng(42)
    x_base = rng.normal(size=d)
    W_base = rng.normal(size=(d, d))
    col_profile = rng.normal(size=d)
    col_profile = col_profile / np.max(np.abs(col_profile))

    Q = hadamard_numpy(d)
    spikes = [0, 10, 25, 50, 100]
    records: list[dict[str, float | int]] = []

    for spike in spikes:
        x = x_base.copy()
        W = W_base.copy()
        if spike > 0:
            x[[3, 120]] = [float(spike), -0.65 * float(spike)]
            W[:, 10] = float(spike) * col_profile

        y_exact = W @ x
        Qx = Q @ x
        W_rot = W @ Q.T

        # Verify exact invariance before quantization on every sweep point
        assert np.linalg.norm(y_exact - (W_rot @ Qx)) < 1e-10

        qx = quant4(x)
        qQx = quant4(Qx)
        qW = quant4(W)
        qW_rot = quant4(W_rot)

        y_w4_raw = qW @ x
        y_w4_rot = qW_rot @ Qx
        y_w4a4_raw = qW @ qx
        y_w4a4_rot = qW_rot @ qQx

        records.append(
            {
                "spike": spike,
                "x_max_raw": peak_abs(x),
                "x_max_rot": peak_abs(Qx),
                "x_zero_pct_raw": float(np.mean(qx == 0.0) * 100.0),
                "x_zero_pct_rot": float(np.mean(qQx == 0.0) * 100.0),
                "x_rel_err_raw": relative_l2_error(x, qx),
                "x_rel_err_rot": relative_l2_error(Qx, qQx),
                "w_max_raw": peak_abs(W),
                "w_max_rot": peak_abs(W_rot),
                "w_rel_err_raw": relative_l2_error(W, qW),
                "w_rel_err_rot": relative_l2_error(W_rot, qW_rot),
                "wx_w4_rel_err_raw": relative_l2_error(y_exact, y_w4_raw),
                "wx_w4_rel_err_rot": relative_l2_error(y_exact, y_w4_rot),
                "wx_w4a4_rel_err_raw": relative_l2_error(y_exact, y_w4a4_raw),
                "wx_w4a4_rel_err_rot": relative_l2_error(y_exact, y_w4a4_rot),
            }
        )

    df = pd.DataFrame(records)
    md_table = dataframe_to_markdown(df, float_fmt="{:.4f}")
    print(md_table)

    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "stage1_sanity_check.csv"
    md_path = tables_dir / "stage1_sanity_check.md"

    df.to_csv(csv_path, index=False, float_format="%.6f")
    md_content = (
        "# Stage 1 Sanity Check — Synthetic Outlier Sweep (`d = 256`)\n\n"
        "Comparison of 4-bit uniform signed quantization (`[-8, 7]`) on $y = Wx$ "
        "without rotation (`_raw`) vs. with normalized Hadamard rotation $Q_{256} = H_{256}/16$ (`_rot`).\n\n"
        + md_table
        + "\n"
    )
    md_path.write_text(md_content, encoding="utf-8")

    print(f"\n  -> Saved CSV table : {csv_path}")
    print(f"  -> Saved MD table  : {md_path}")
    return df


def main() -> None:
    set_cpu_seed(42)
    check_slide_95()
    check_orthogonal_group_properties(atol=1e-5)
    run_synthetic_outlier_sweep()
    print("\nALL STAGE 1 CPU SANITY CHECKS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
