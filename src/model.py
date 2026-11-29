"""SmallMLP architecture with power-of-2 hidden layers and 4-bit Hadamard PTQ inference."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hadamard import get_default_device, get_rotation_matrix, verify_orthogonality
from src.quantize import quant4

VALID_MODES = (
    "fp32",
    "fp32_rotated",
    "w4",
    "w4_hadamard",
    "w4a4",
    "w4a4_hadamard",
)


class SmallMLP(nn.Module):
    """Compact 3-layer MLP (784 -> 512 -> 256 -> 10) with power-of-2 hidden widths."""

    def __init__(
        self,
        in_dim: int = 784,
        hidden1: int = 512,
        hidden2: int = 256,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.num_classes = num_classes

        self.fc1 = nn.Linear(in_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)


def build_model_rotations(
    model: SmallMLP,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    verify: bool = True,
    randomize_signs: bool = True,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Construct orthogonal Hadamard rotation matrices (Q_784, Q_512, Q_256) for each layer.

    When `randomize_signs=True` (QuaRot Randomized Hadamard Transform), multiplies columns
    by deterministic Rademacher signs s in {-1, +1}^d so non-negative ReLU activations do not
    accumulate a constructive DC spike along Sylvester's all-ones first row.
    """
    target_device = get_default_device() if device is None else torch.device(device)
    dims = {"fc1": model.in_dim, "fc2": model.hidden1, "fc3": model.hidden2}
    gen = torch.Generator(device="cpu").manual_seed(seed)

    rotations: dict[str, torch.Tensor] = {}
    for name, dim in dims.items():
        Q = get_rotation_matrix(dim, backend="torch", device=target_device, dtype=dtype)
        if randomize_signs:
            signs = (torch.randint(0, 2, (dim,), generator=gen, dtype=dtype) * 2.0 - 1.0).to(target_device)
            Q = Q * signs.unsqueeze(0)
        if verify:
            verify_orthogonality(Q, atol=1e-5, raise_on_fail=True)
        rotations[name] = Q
    return rotations


def make_channel_scale(
    dim: int = 512,
    alpha: float = 1.0,
    num_outlier_channels: int = 4,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create invertible diagonal scaling d in R^dim_{>0} for LLM-style outlier stress testing.

    Multiplies the first `num_outlier_channels` activations by `alpha` (activation outliers)
    and divides the next `num_outlier_channels` activations by `alpha` so the corresponding
    columns of W2 are multiplied by `alpha` (weight outliers), preserving h1 @ W2^T = tilde_h1 @ tilde_W2^T.
    """
    if alpha <= 0:
        raise ValueError(f"Outlier scale alpha must be positive, got {alpha}.")
    if 2 * num_outlier_channels > dim:
        raise ValueError(f"2 * num_outlier_channels ({2 * num_outlier_channels}) exceeds dim={dim}.")

    target_device = get_default_device() if device is None else torch.device(device)
    scale = torch.ones(dim, device=target_device, dtype=dtype)
    if alpha != 1.0 and num_outlier_channels > 0:
        k = num_outlier_channels
        scale[:k] = float(alpha)
        scale[k : 2 * k] = 1.0 / float(alpha)
    return scale


def _apply_linear_mode(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    mode: str,
    Q: torch.Tensor | None,
) -> torch.Tensor:
    """Execute one linear layer y = x W^T + b under the selected quantization/rotation mode."""
    if mode == "fp32":
        return F.linear(x, weight, bias)

    if mode == "w4":
        w_q = quant4(weight)
        return F.linear(x, w_q, bias)

    if mode == "w4a4":
        x_q = quant4(x, axis=-1)
        w_q = quant4(weight)
        return F.linear(x_q, w_q, bias)

    if Q is None:
        raise ValueError(f"Rotation matrix Q is required for mode={mode!r}.")

    # Row-batch form of Q x and W Q^T: (x @ Q.T) @ (weight @ Q.T).T == x @ weight.T
    x_rot = x @ Q.T
    w_rot = weight @ Q.T

    if mode == "fp32_rotated":
        return F.linear(x_rot, w_rot, bias)

    if mode == "w4_hadamard":
        w_rot_q = quant4(w_rot)
        return F.linear(x_rot, w_rot_q, bias)

    if mode == "w4a4_hadamard":
        x_rot_q = quant4(x_rot, axis=-1)
        w_rot_q = quant4(w_rot)
        return F.linear(x_rot_q, w_rot_q, bias)

    raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}.")


def forward_quantized(
    model: SmallMLP,
    x: torch.Tensor,
    mode: str = "fp32",
    rotations: dict[str, torch.Tensor] | None = None,
    channel_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SmallMLP inference under FP32, 4-bit, or Hadamard + 4-bit PTQ modes."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}.")

    needs_rot = mode in ("fp32_rotated", "w4_hadamard", "w4a4_hadamard")
    if needs_rot and rotations is None:
        raise ValueError(f"rotations dict must be provided when mode={mode!r}.")

    with torch.no_grad():
        x_flat = x.view(x.size(0), -1)
        q1 = rotations["fc1"] if rotations is not None else None
        q2 = rotations["fc2"] if rotations is not None else None
        q3 = rotations["fc3"] if rotations is not None else None

        h1 = F.relu(_apply_linear_mode(x_flat, model.fc1.weight, model.fc1.bias, mode, q1))

        w2 = model.fc2.weight
        if channel_scale is not None:
            scale = channel_scale.to(device=h1.device, dtype=h1.dtype)
            h1 = h1 * scale.unsqueeze(0)
            w2 = w2 / scale.unsqueeze(0)

        h2 = F.relu(_apply_linear_mode(h1, w2, model.fc2.bias, mode, q2))
        logits = _apply_linear_mode(h2, model.fc3.weight, model.fc3.bias, mode, q3)
        return logits


def collect_fp32_layer_inputs(
    model: SmallMLP,
    x: torch.Tensor,
    channel_scale: torch.Tensor | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return exact (input_activations, effective_weight) pairs per layer for Phase 4 analysis."""
    with torch.no_grad():
        x0 = x.view(x.size(0), -1)
        w1 = model.fc1.weight
        h1 = F.relu(F.linear(x0, w1, model.fc1.bias))

        w2 = model.fc2.weight
        if channel_scale is not None:
            scale = channel_scale.to(device=h1.device, dtype=h1.dtype)
            h1 = h1 * scale.unsqueeze(0)
            w2 = w2 / scale.unsqueeze(0)

        h2 = F.relu(F.linear(h1, w2, model.fc2.bias))
        w3 = model.fc3.weight
        return {
            "fc1": (x0, w1),
            "fc2": (h1, w2),
            "fc3": (h2, w3),
        }
