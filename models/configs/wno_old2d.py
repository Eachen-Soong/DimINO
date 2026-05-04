from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict

from ..WNO_old.wno2d_Darcy_dwt_v3 import WNO2d


@dataclass
class WNOOld2dConfig:
    wavelet: str = "db2"
    level: int = 1
    uplifting_dim: int = 40
    wavelet_layers: int = 4
    grid_range_x: float = 1.0
    grid_range_y: float = 1.0
    omega: int = 8
    padding: int = 1
    in_out_size: int = 144
    size_ratio: float = 4 / 3
    in_channel_dim: int = 2
    out_channel_dim: int = 4

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any] | None) -> "WNOOld2dConfig":
        payload = payload or {}
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in payload.items() if k in valid}
        return cls(**kwargs)


def build_model(cfg: WNOOld2dConfig):
    h = int(cfg.in_out_size)
    w = int(int(cfg.in_out_size) * float(cfg.size_ratio))
    return WNO2d(
        width=int(cfg.uplifting_dim),
        level=int(cfg.level),
        layers=int(cfg.wavelet_layers),
        size=[h, w],
        wavelet=cfg.wavelet,
        in_channel=int(cfg.in_channel_dim) + 2,
        out_channel=int(cfg.out_channel_dim),
        grid_range=[float(cfg.grid_range_x), float(cfg.grid_range_y)],
        omega=int(cfg.omega),
        padding=int(cfg.padding),
    )
