"""4-bit uniform signed quantization and error measurement utilities."""

from __future__ import annotations

import numpy as np
import torch

QMIN_4BIT = -8
QMAX_4BIT = 7


def quant4(
    v: np.ndarray | torch.Tensor,
    axis: int | tuple[int, ...] | None = None,
) -> np.ndarray | torch.Tensor:
    """Symmetric 4-bit signed uniform quantization (16 levels in [-8, 7]).

    Matches Slide 95 when axis=None:
        s = max(|v|) / 7
        quant4(v) = clip(round(v / s), -8, 7) * s

    When axis is given (e.g., axis=-1), computes an independent scale along that
    axis with keepdims=True (useful for per-sample activations or per-channel weights).
    """
    if isinstance(v, np.ndarray):
        arr = v.astype(np.float64) if np.issubdtype(v.dtype, np.integer) else v
        s = np.max(np.abs(arr), axis=axis, keepdims=(axis is not None)) / QMAX_4BIT
        s_safe = np.where(s > 0, s, np.ones_like(s))
        q = np.clip(np.round(arr / s_safe), QMIN_4BIT, QMAX_4BIT)
        return (q * s).astype(arr.dtype, copy=False)

    if isinstance(v, torch.Tensor):
        with torch.no_grad():
            tensor = v.float() if not v.is_floating_point() else v
            if axis is None:
                s = tensor.abs().amax() / QMAX_4BIT
            else:
                s = tensor.abs().amax(dim=axis, keepdim=True) / QMAX_4BIT
            s_safe = torch.where(s > 0, s, torch.ones_like(s))
            q = torch.clamp(torch.round(tensor / s_safe), QMIN_4BIT, QMAX_4BIT)
            return q * s

    raise TypeError(f"Unsupported input type: {type(v)!r}.")


def quant4_per_channel(
    W: np.ndarray | torch.Tensor,
    axis: int = -1,
) -> np.ndarray | torch.Tensor:
    """Optional secondary comparison: 4-bit quantization per row/channel."""
    return quant4(W, axis=axis)


def peak_abs(v: np.ndarray | torch.Tensor) -> float:
    """Return peak magnitude max(|v|) as a Python float."""
    if isinstance(v, np.ndarray):
        return float(np.max(np.abs(v))) if v.size > 0 else 0.0
    if isinstance(v, torch.Tensor):
        with torch.no_grad():
            return float(v.abs().amax().item()) if v.numel() > 0 else 0.0
    raise TypeError(f"Unsupported input type: {type(v)!r}.")


def relative_l2_error(
    v: np.ndarray | torch.Tensor,
    v_quant: np.ndarray | torch.Tensor,
) -> float:
    """Return relative Euclidean/Frobenius L2 error ||v - v_quant||_2 / ||v||_2."""
    if isinstance(v, np.ndarray) and isinstance(v_quant, np.ndarray):
        v_f = v.astype(np.float64, copy=False).ravel()
        vq_f = v_quant.astype(np.float64, copy=False).ravel()
        denom = float(np.linalg.norm(v_f))
        num = float(np.linalg.norm(v_f - vq_f))
        if denom == 0.0:
            return 0.0 if num == 0.0 else float("inf")
        return num / denom

    if isinstance(v, torch.Tensor) and isinstance(v_quant, torch.Tensor):
        with torch.no_grad():
            v_f = v.float()
            vq_f = v_quant.float()
            denom = float(torch.linalg.vector_norm(v_f).item())
            num = float(torch.linalg.vector_norm(v_f - vq_f).item())
            if denom == 0.0:
                return 0.0 if num == 0.0 else float("inf")
            return num / denom

    raise TypeError(
        f"Mismatched or unsupported types: {type(v)!r} vs {type(v_quant)!r}."
    )
