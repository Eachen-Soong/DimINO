from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class KHeadConfig:
    k: int = 1
    out_channels_per_head: Optional[int] = None


class KHeadWrapper(nn.Module):
    """Reshape a single-tensor (B, K*C, H, W) output into (B, K, C, H, W).

    This is a lightweight wrapper: it does not add parameters. The base model must
    be configured so that its output channels equals k * out_channels_per_head.
    """

    def __init__(self, base: nn.Module, *, k: int, out_channels_per_head: int) -> None:
        super().__init__()
        if k <= 0:
            raise ValueError("k must be positive")
        if out_channels_per_head <= 0:
            raise ValueError("out_channels_per_head must be positive")
        self.base = base
        self.k = int(k)
        self.out_channels_per_head = int(out_channels_per_head)

    def forward(self, **inputs: Any) -> torch.Tensor:
        out = self.base(**inputs)
        if not torch.is_tensor(out):
            raise TypeError(f"Expected tensor output, got {type(out)!r}")
        if out.ndim != 4:
            raise ValueError(f"Expected output shaped (B,C,H,W), got {tuple(out.shape)}")
        b, c, h, w = (int(out.shape[0]), int(out.shape[1]), int(out.shape[2]), int(out.shape[3]))
        expected = self.k * self.out_channels_per_head
        if c != expected:
            raise ValueError(
                "KHeadWrapper expected channel dim "
                f"{expected} (=k*out_channels_per_head), got {c}."
            )
        return out.view(b, self.k, self.out_channels_per_head, h, w)


def maybe_wrap_k_head(
    model: nn.Module,
    *,
    k: int,
    out_channels_per_head: int,
) -> nn.Module:
    if int(k) <= 1:
        return model
    return KHeadWrapper(model, k=int(k), out_channels_per_head=int(out_channels_per_head))

