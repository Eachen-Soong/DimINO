from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List

from ..neuralop.models.new_fno import DimFNO


@dataclass
class FNOConfig:
    n_modes: int = 21
    num_prod: int = 2
    n_layers: int = 4
    raw_in_channels: int = 1
    raw_in_consts: int = 0
    out_channels: int = 1
    n_dim: int = 1
    pos_encoding: bool = True
    hidden_channels: int = 32
    lifting_channels: int = 256
    projection_channels: int = 64
    factorization: str = ""
    channel_mixing: str = ""
    mixing_layers: int = 2
    rank: float = 0.42
    norm: str = ""
    preactivation: bool = False
    prediction_dims: List[int] = field(default_factory=list)
    num_consts: int = 2

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any] | None) -> "FNOConfig":
        payload = payload or {}
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in payload.items() if k in valid}
        return cls(**kwargs)


def build_model(cfg: FNOConfig):
    n_modes = [int(cfg.n_modes)] * int(cfg.n_dim)
    norm = cfg.norm if cfg.norm else None
    return DimFNO(
        in_channels=int(cfg.raw_in_channels),
        in_consts=int(cfg.raw_in_consts),
        out_channels=int(cfg.out_channels),
        n_modes=n_modes,
        hidden_channels=int(cfg.hidden_channels),
        lifting_channels=int(cfg.lifting_channels),
        projection_channels=int(cfg.projection_channels),
        n_layers=int(cfg.n_layers),
        factorization=cfg.factorization,
        channel_mixing=cfg.channel_mixing,
        mixing_layers=int(cfg.mixing_layers),
        rank=float(cfg.rank),
        num_prod=int(cfg.num_prod),
        norm=norm,
        num_consts=int(cfg.num_consts),
        align_prediction_dims=list(cfg.prediction_dims),
        preactivation=bool(cfg.preactivation),
        positional_encoding=bool(cfg.pos_encoding),
    )
