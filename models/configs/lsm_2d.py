from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List

from ..neuralop.models.LSM.LSM_2D import LSM_2D


@dataclass
class LSM2DConfig:
    in_dim: int = 1
    out_dim: int = 1
    pos_encoding: bool = True
    d_model: int = 64
    num_basis: int = 12
    num_token: int = 4
    patch_size: List[int] = field(default_factory=lambda: [6, 6])
    padding: List[int] = field(default_factory=lambda: [11, 11])
    channel_mixing: str = ""
    num_prod: int = 2

    @classmethod
    def from_mapping(cls, payload: Dict[str, Any] | None) -> "LSM2DConfig":
        payload = payload or {}
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in payload.items() if k in valid}
        if isinstance(kwargs.get("patch_size"), str):
            kwargs["patch_size"] = [int(x) for x in str(kwargs["patch_size"]).split(",")]
        if isinstance(kwargs.get("padding"), str):
            kwargs["padding"] = [int(x) for x in str(kwargs["padding"]).split(",")]
        return cls(**kwargs)


def build_model(cfg: LSM2DConfig):
    in_channels = int(cfg.in_dim) + (2 if bool(cfg.pos_encoding) else 0)
    return LSM_2D(
        in_dim=in_channels,
        out_dim=int(cfg.out_dim),
        pos_encoding=bool(cfg.pos_encoding),
        d_model=int(cfg.d_model),
        num_token=int(cfg.num_token),
        num_basis=int(cfg.num_basis),
        patch_size=[int(x) for x in cfg.patch_size],
        padding=[int(x) for x in cfg.padding],
        channel_mixing=cfg.channel_mixing,
        num_prod=int(cfg.num_prod),
    )
