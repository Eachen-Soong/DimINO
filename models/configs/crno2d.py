from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Dict

from ..CROP.CROP import CRNO2d


@dataclass
class CRNO2dConfig:
    modes: int = 24
    ini_channels: int = 32
    n_layers: int = 3
    n_res: int = 4
    n_res_neck: int = 6
    in_out_size: int = 64
    latent_size: int = 64
    size_ratio: float = 4 / 3
    in_channel_dim: int = 1
    out_channel_dim: int = 1
    use_bn: bool = True

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any] | None) -> "CRNO2dConfig":
        payload = payload or {}
        aliases = {
            "N_layers": "n_layers",
            "N_res": "n_res",
            "N_res_neck": "n_res_neck",
        }
        normalized = {}
        for key, value in payload.items():
            normalized[aliases.get(key, key)] = value
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in normalized.items() if k in valid}
        return cls(**kwargs)


def build_model(cfg: CRNO2dConfig):
    return CRNO2d(
        in_dim=int(cfg.in_channel_dim),
        out_dim=int(cfg.out_channel_dim),
        in_out_size=int(cfg.in_out_size),
        latent_size=int(cfg.latent_size),
        modes=int(cfg.modes),
        N_layers=int(cfg.n_layers),
        N_res=int(cfg.n_res),
        N_res_neck=int(cfg.n_res_neck),
        ini_channel=int(cfg.ini_channels),
        size_ratio=float(cfg.size_ratio),
        use_bn=bool(cfg.use_bn),
    )
