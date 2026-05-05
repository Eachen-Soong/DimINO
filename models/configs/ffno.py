from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List

from ..neuralop.models.new_fno import F_FNO2D


@dataclass
class FFNOConfig:
    n_modes: int = 16
    num_prod: int = 2
    n_layers: int = 4
    raw_in_channels: int = 1
    raw_in_consts: int = 0
    out_channels: int = 1
    n_dim: int = 2
    hidden_channels: int = 32
    lifting_channels: int = 64
    projection_channels: int = 64
    factorization: str = ""
    channel_mixing: str = ""
    ffno_channel_mixing: str = "add"
    rank: float = 0.42
    norm: str = ""
    preactivation: bool = False
    prediction_dims: List[int] = field(default_factory=list)
    num_consts: int = 2

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any] | None) -> "FFNOConfig":
        payload = payload or {}
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in payload.items() if k in valid}
        return cls(**kwargs)


def build_model(cfg: FFNOConfig):
    if int(cfg.n_dim) != 2:
        raise ValueError(f"FFNO supports only 2D inputs, got n_dim={cfg.n_dim}.")

    n_modes = [int(cfg.n_modes)] * int(cfg.n_dim)
    norm = cfg.norm if cfg.norm else None
    factorization = cfg.factorization if cfg.factorization else None
    return F_FNO2D(
        in_channels=int(cfg.raw_in_channels),
        out_channels=int(cfg.out_channels),
        n_modes=n_modes,
        hidden_channels=int(cfg.hidden_channels),
        lifting_channels=int(cfg.lifting_channels),
        projection_channels=int(cfg.projection_channels),
        n_layers=int(cfg.n_layers),
        factorization=factorization,
        channel_mixing=cfg.channel_mixing,
        ffno_channel_mixing=str(cfg.ffno_channel_mixing),
        rank=float(cfg.rank),
        num_prod=int(cfg.num_prod),
        norm=norm,
        preactivation=bool(cfg.preactivation),
    )
