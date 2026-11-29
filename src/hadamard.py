"""Normalized Hadamard and block-diagonal orthogonal rotation utilities."""

from __future__ import annotations

import math
import numpy as np
import torch


def get_default_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_power_of_two(d: int) -> bool:
    """Check whether integer d >= 1 is an exact power of two."""
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)):
        return False
    val = int(d)
    return val > 0 and (val & (val - 1)) == 0


def largest_power_of_two_divisor(d: int) -> int:
    """Return the largest power-of-two factor dividing positive integer d."""
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) <= 0:
        raise ValueError(f"Dimension d must be a positive integer, got {d!r}.")
    val = int(d)
    return val & -val


def hadamard_numpy(d: int, dtype=np.float64) -> np.ndarray:
    """Construct normalized Sylvester Hadamard matrix Q = H_d / sqrt(d) on CPU."""
    if not is_power_of_two(d):
        raise ValueError(f"Hadamard dimension must be a power of 2, got d={d}.")

    dim = int(d)
    H = np.array([[1.0]], dtype=dtype)
    while H.shape[0] < dim:
        H = np.block([[H, H], [H, -H]])
    return (H / math.sqrt(dim)).astype(dtype, copy=False)


def hadamard_torch(
    d: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct normalized Sylvester Hadamard matrix Q = H_d / sqrt(d) in PyTorch."""
    if not is_power_of_two(d):
        raise ValueError(f"Hadamard dimension must be a power of 2, got d={d}.")

    dim = int(d)
    target_device = get_default_device() if device is None else torch.device(device)
    H = torch.ones((1, 1), device=target_device, dtype=dtype)
    while H.shape[0] < dim:
        top = torch.cat([H, H], dim=1)
        bottom = torch.cat([H, -H], dim=1)
        H = torch.cat([top, bottom], dim=0)
    return H / math.sqrt(dim)


def block_hadamard_numpy(
    d: int,
    block_size: int | None = None,
    dtype=np.float64,
) -> np.ndarray:
    """Construct block-diagonal orthogonal matrix I_{d/b} (x) (H_b / sqrt(b)) in NumPy."""
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) <= 0:
        raise ValueError(f"Dimension d must be a positive integer, got {d!r}.")

    dim = int(d)
    b = largest_power_of_two_divisor(dim) if block_size is None else int(block_size)
    if not is_power_of_two(b) or dim % b != 0:
        raise ValueError(f"block_size={b} must be a power of 2 dividing d={dim}.")

    Q_block = hadamard_numpy(b, dtype=dtype)
    num_blocks = dim // b
    return np.kron(np.eye(num_blocks, dtype=dtype), Q_block)


def block_hadamard_torch(
    d: int,
    block_size: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct block-diagonal orthogonal matrix I_{d/b} (x) (H_b / sqrt(b)) in PyTorch."""
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or int(d) <= 0:
        raise ValueError(f"Dimension d must be a positive integer, got {d!r}.")

    dim = int(d)
    target_device = get_default_device() if device is None else torch.device(device)
    b = largest_power_of_two_divisor(dim) if block_size is None else int(block_size)
    if not is_power_of_two(b) or dim % b != 0:
        raise ValueError(f"block_size={b} must be a power of 2 dividing d={dim}.")

    Q_block = hadamard_torch(b, device=target_device, dtype=dtype)
    num_blocks = dim // b
    eye = torch.eye(num_blocks, device=target_device, dtype=dtype)
    return torch.kron(eye, Q_block)


def get_rotation_matrix(
    d: int,
    block_size: int | None = None,
    backend: str = "torch",
    device: torch.device | str | None = None,
    dtype=None,
) -> np.ndarray | torch.Tensor:
    """Return full normalized Hadamard if d = 2^k, otherwise block-diagonal Hadamard."""
    if backend == "numpy":
        np_dtype = np.float64 if dtype is None else dtype
        if block_size is None and is_power_of_two(d):
            return hadamard_numpy(d, dtype=np_dtype)
        return block_hadamard_numpy(d, block_size=block_size, dtype=np_dtype)

    if backend == "torch":
        th_dtype = torch.float32 if dtype is None else dtype
        if block_size is None and is_power_of_two(d):
            return hadamard_torch(d, device=device, dtype=th_dtype)
        return block_hadamard_torch(d, block_size=block_size, device=device, dtype=th_dtype)

    raise ValueError(f"Unsupported backend {backend!r}; expected 'torch' or 'numpy'.")


def verify_orthogonality(
    Q: np.ndarray | torch.Tensor,
    atol: float = 1e-5,
    raise_on_fail: bool = True,
) -> float:
    """Verify Q^T Q == I within atol and return Frobenius error ||Q^T Q - I||_F."""
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {tuple(Q.shape)}.")

    d = Q.shape[0]
    if isinstance(Q, np.ndarray):
        eye = np.eye(d, dtype=Q.dtype)
        prod = Q.T @ Q
        frob_err = float(np.linalg.norm(prod - eye, ord="fro"))
        is_orthogonal = bool(np.allclose(prod, eye, atol=atol)) and (frob_err < atol)
    elif isinstance(Q, torch.Tensor):
        with torch.no_grad():
            eye = torch.eye(d, device=Q.device, dtype=Q.dtype)
            prod = Q.T @ Q
            frob_err = float(torch.linalg.matrix_norm(prod - eye, ord="fro").item())
            is_orthogonal = bool(torch.allclose(prod, eye, atol=atol)) and (frob_err < atol)
    else:
        raise TypeError(f"Unsupported matrix type: {type(Q)!r}.")

    if raise_on_fail and not is_orthogonal:
        raise AssertionError(
            f"Orthogonality check failed for d={d}: ||Q^T Q - I||_F = {frob_err:.3e} (atol={atol})."
        )
    return frob_err
