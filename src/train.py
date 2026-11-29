"""Train baseline FP32 SmallMLP on Fashion-MNIST (or MNIST) using GPU when available."""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hadamard import get_default_device
from src.model import SmallMLP

DATASET_STATS: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "fashion_mnist": ((0.2860,), (0.3530,)),
    "mnist": ((0.1307,), (0.3081,)),
}


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_dataset_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    if key == "fmnist":
        key = "fashion_mnist"
    if key not in DATASET_STATS:
        raise ValueError(f"Unsupported dataset {name!r}; choose 'fashion_mnist' or 'mnist'.")
    return key


def get_dataloaders(
    dataset_name: str = "fashion_mnist",
    data_dir: Path | str | None = None,
    batch_size: int = 256,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build deterministic train and test DataLoaders for Fashion-MNIST or MNIST."""
    key = normalize_dataset_name(dataset_name)
    mean, std = DATASET_STATS[key]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    root = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "data")
    dataset_cls = datasets.FashionMNIST if key == "fashion_mnist" else datasets.MNIST

    train_set = dataset_cls(root=str(root), train=True, download=True, transform=transform)
    test_set = dataset_cls(root=str(root), train=False, download=True, transform=transform)

    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        generator=gen,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    return train_loader, test_loader


def evaluate_fp32(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate average cross-entropy loss and accuracy (%) inside torch.no_grad()."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_sz = labels.size(0)
            total_loss += loss.item() * batch_sz
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_sz

    return total_loss / total, (correct / total) * 100.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FP32 SmallMLP baseline.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="fashion_mnist",
        help="Dataset to train on: 'fashion_mnist' (default) or 'mnist'.",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes.")
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Abort immediately with an error if a CUDA GPU is not available.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=str(PROJECT_ROOT / "results" / "checkpoints" / "mlp_fp32.pt"),
        help="Output path for the best FP32 model checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_key = normalize_dataset_name(args.dataset)
    device = get_default_device()
    if args.require_cuda and device.type != "cuda":
        raise RuntimeError(
            "CUDA GPU is required (--require-cuda), but torch.cuda.is_available() is False. "
            "Stopping without falling back to CPU."
        )

    gpu_desc = f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""

    print("=" * 76)
    print(f"Training SmallMLP (784 -> 512 -> 256 -> 10) on {dataset_key}")
    print(f"Device: {device}{gpu_desc} | Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print("=" * 76)

    train_loader, test_loader = get_dataloaders(
        dataset_name=dataset_key,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = SmallMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_test_acc = -1.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_sz = labels.size(0)
            running_loss += loss.item() * batch_sz
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_total += batch_sz

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / running_total
        train_acc = (running_correct / running_total) * 100.0
        test_loss, test_acc = evaluate_fp32(model, test_loader, criterion, device)
        elapsed = time.perf_counter() - t0

        is_best = test_acc > best_test_acc
        if is_best:
            best_test_acc = test_acc
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
        )

        marker = " *best*" if is_best else ""
        print(
            f"Epoch {epoch:2d}/{args.epochs:2d} ({elapsed:4.1f}s) | lr={current_lr:.5f} | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:6.2f}% | "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:6.2f}%{marker}"
        )

    assert best_state_dict is not None
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state_dict,
        "dataset": dataset_key,
        "arch": {
            "in_dim": model.in_dim,
            "hidden1": model.hidden1,
            "hidden2": model.hidden2,
            "num_classes": model.num_classes,
        },
        "best_epoch": best_epoch,
        "best_test_acc": best_test_acc,
        "seed": args.seed,
        "history": history,
    }
    torch.save(checkpoint, save_path)
    print("-" * 76)
    print(f"Best Test Accuracy: {best_test_acc:.2f}% (Epoch {best_epoch}) -> Saved to {save_path}")


if __name__ == "__main__":
    main()
