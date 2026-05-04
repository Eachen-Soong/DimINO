from __future__ import annotations

from typing import Any

import torch


class RelativeLpLoss:
    def __init__(self, p: int = 2) -> None:
        self.p = int(p)

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = torch.norm((pred - target).reshape(pred.shape[0], -1), p=self.p, dim=1)
        base = torch.norm(target.reshape(target.shape[0], -1), p=self.p, dim=1)
        return diff / torch.clamp(base, min=1.0e-12)


class RelativeH1Loss1D:
    def __init__(self, fix_boundary: bool = False) -> None:
        self.fix_boundary = bool(fix_boundary)

    def central_diff(self, x: torch.Tensor, h: float) -> torch.Tensor:
        dx = (torch.roll(x, -1, dims=-1) - torch.roll(x, 1, dims=-1)) / (2.0 * h)
        if self.fix_boundary:
            dx[..., 0] = (x[..., 1] - x[..., 0]) / h
            dx[..., -1] = (x[..., -1] - x[..., -2]) / h
        return dx

    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim != 3 or target.ndim != 3:
            raise ValueError("RelativeH1Loss1D expects tensors with shape [B,T,X].")
        h = 1.0 / float(pred.shape[-1])
        pred_dx = self.central_diff(pred, h)
        target_dx = self.central_diff(target, h)

        diff0 = (pred - target).reshape(pred.shape[0], -1)
        diff1 = (pred_dx - target_dx).reshape(pred.shape[0], -1)
        base0 = target.reshape(target.shape[0], -1)
        base1 = target_dx.reshape(target.shape[0], -1)

        num = torch.sqrt(torch.sum(diff0 * diff0, dim=1) + torch.sum(diff1 * diff1, dim=1))
        den = torch.sqrt(torch.sum(base0 * base0, dim=1) + torch.sum(base1 * base1, dim=1))
        return num / torch.clamp(den, min=1.0e-12)


def build_train_loss(name: str) -> Any:
    key = str(name).strip().lower()
    if key in {"rel_l2", "l2", "rel-l2"}:
        return RelativeLpLoss(p=2)
    if key in {"rel_l1", "l1", "rel-l1"}:
        return RelativeLpLoss(p=1)
    if key in {"rel_h1", "h1", "rel-h1"}:
        return RelativeH1Loss1D()
    raise ValueError(f"Unsupported training loss: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, optimization: dict[str, Any]):
    scheduler_name = str(optimization.get("scheduler", "plateau")).strip().lower()
    if scheduler_name == "none":
        return None
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(optimization.get("scheduler_factor", 0.5)),
            patience=int(optimization.get("scheduler_patience", 10)),
            min_lr=float(optimization.get("min_lr", 1.0e-6)),
        )
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(optimization["epochs"]),
            eta_min=float(optimization.get("min_lr", 1.0e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")
