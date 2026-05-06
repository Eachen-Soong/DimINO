from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Mapping

from einops import repeat
import torch
import torch.nn as nn

from .registry import build_model as build_backbone_model, canonical_model_name
from .neuralop.models.fno import FNO1d, FNO2d


@dataclass(frozen=True)
class FNOTimeConfig:
    n_modes: int = 16
    num_prod: int = 2
    n_layers: int = 4
    raw_in_channels: int = 1
    raw_in_consts: int = 0
    out_channels: int = 1
    n_dim: int = 1
    pos_encoding: bool = False
    hidden_channels: int = 32
    lifting_channels: int = 64
    projection_channels: int = 64
    factorization: str = ""
    channel_mixing: str = ""
    mixing_layers: int = 2
    rank: float = 0.42
    norm: str = ""
    preactivation: bool = False
    num_consts: int = 4


@dataclass(frozen=True)
class DimTimeConfig:
    task_family: str = "advection"
    field_scale_exponent: float = 0.0
    time_scale_exponent: float = 1.0
    use_time_input: bool = False
    input_channel_scale_exponents: tuple[float, ...] = ()
    reference_delta_t: float = 1.0


class SimilarityCharacteristicExtractor(nn.Module):
    def __init__(
        self,
        field_scale_exponent: float = 0.0,
        scale_index: int = 0,
        input_channel_scale_exponents: tuple[float, ...] = (),
    ) -> None:
        super().__init__()
        self.field_scale_exponent = float(field_scale_exponent)
        self.scale_index = int(scale_index)
        self.input_channel_scale_exponents = tuple(float(x) for x in input_channel_scale_exponents)

    def forward(self, x: torch.Tensor, *, consts: torch.Tensor | None = None) -> torch.Tensor:
        if consts is None or consts.ndim != 2:
            raise ValueError("SimilarityCharacteristicExtractor requires consts with shape [B,C].")
        scale = consts[:, self.scale_index : self.scale_index + 1]
        if not self.input_channel_scale_exponents:
            return torch.pow(torch.clamp(scale, min=1.0e-12), self.field_scale_exponent)
        if x.ndim < 3:
            raise ValueError(f"Expected spatial tensor for channel scaling, got shape {tuple(x.shape)}.")
        if x.shape[1] != len(self.input_channel_scale_exponents):
            raise ValueError(
                f"Input channel mismatch: tensor has {x.shape[1]} channels but "
                f"{len(self.input_channel_scale_exponents)} exponents were configured."
            )
        factors = torch.tensor(
            [float(exp) for exp in self.input_channel_scale_exponents],
            dtype=scale.dtype,
            device=scale.device,
        )
        factors = torch.pow(torch.clamp(scale, min=1.0e-12), factors.view(1, -1))
        return factors


def _normalize_fno_config(payload: Mapping[str, Any] | None) -> FNOTimeConfig:
    if payload is None:
        return FNOTimeConfig()
    valid = {field.name for field in fields(FNOTimeConfig)}
    return FNOTimeConfig(**{key: value for key, value in dict(payload).items() if key in valid})


def _normalize_dimtime_config(payload: Mapping[str, Any] | DimTimeConfig | None) -> DimTimeConfig:
    if payload is None:
        return DimTimeConfig()
    if isinstance(payload, DimTimeConfig):
        return payload
    valid = {field.name for field in fields(DimTimeConfig)}
    return DimTimeConfig(**{key: value for key, value in dict(payload).items() if key in valid})


def build_fno_backbone(
    model_config: Mapping[str, Any] | None = None,
    *,
    extra_in_channels: int = 0,
) -> nn.Module:
    cfg = _normalize_fno_config(model_config)
    in_channels = int(cfg.raw_in_channels) + int(extra_in_channels)
    if int(cfg.n_dim) == 1:
        return FNO1d(
            n_modes_height=int(cfg.n_modes),
            hidden_channels=int(cfg.hidden_channels),
            in_channels=in_channels,
            out_channels=int(cfg.out_channels),
            lifting_channels=int(cfg.lifting_channels),
            projection_channels=int(cfg.projection_channels),
            n_layers=int(cfg.n_layers),
            use_mlp=False,
            factorization=None if not cfg.factorization else cfg.factorization,
            rank=float(cfg.rank),
            preactivation=bool(cfg.preactivation),
        )
    if int(cfg.n_dim) == 2:
        return FNO2d(
            n_modes_height=int(cfg.n_modes),
            n_modes_width=int(cfg.n_modes),
            hidden_channels=int(cfg.hidden_channels),
            in_channels=in_channels,
            out_channels=int(cfg.out_channels),
            lifting_channels=int(cfg.lifting_channels),
            projection_channels=int(cfg.projection_channels),
            n_layers=int(cfg.n_layers),
            use_mlp=False,
            factorization=None if not cfg.factorization else cfg.factorization,
            rank=float(cfg.rank),
            preactivation=bool(cfg.preactivation),
        )
    raise ValueError(f"Unsupported n_dim for original FNO backbone: {cfg.n_dim}")


def build_backbone(
    model_name: str,
    model_config: Mapping[str, Any] | None = None,
    *,
    extra_in_channels: int = 0,
) -> nn.Module:
    canonical_name = canonical_model_name(model_name)
    if canonical_name == "FNO":
        return build_fno_backbone(model_config, extra_in_channels=extra_in_channels)

    payload = dict(model_config or {})
    n_dim = int(payload.get("n_dim", 2))
    if n_dim != 2:
        raise ValueError(f"{canonical_name} supports only 2D inputs, got n_dim={n_dim}.")

    raw_in_channels = int(payload.get("raw_in_channels", payload.get("in_dim", 1)))
    out_channels = int(payload.get("out_channels", payload.get("out_dim", 1)))
    in_channels = raw_in_channels + int(extra_in_channels)

    if canonical_name == "FFNO":
        payload["raw_in_channels"] = in_channels
        payload["out_channels"] = out_channels
        payload["n_dim"] = n_dim
    elif canonical_name == "CRNO2d":
        payload["in_channel_dim"] = in_channels
        payload["out_channel_dim"] = out_channels
    elif canonical_name == "WNO2d":
        payload["in_channel_dim"] = in_channels
        payload["out_channel_dim"] = out_channels
    elif canonical_name == "LSM_2D":
        payload["in_dim"] = in_channels
        payload["out_dim"] = out_channels
    else:
        raise ValueError(f"Unsupported backbone for DimTime wrappers: {canonical_name}")

    return build_backbone_model(canonical_name, payload)


def broadcast_const_channels(values: torch.Tensor, spatial_shape: tuple[int, ...]) -> torch.Tensor:
    if len(spatial_shape) == 1:
        return repeat(values, "b c -> b c x", x=spatial_shape[0])
    if len(spatial_shape) == 2:
        return repeat(values, "b c -> b c x y", x=spatial_shape[0], y=spatial_shape[1])
    raise ValueError(f"Unsupported spatial rank for constant broadcast: {spatial_shape}")


class TimeConcatModel(nn.Module):
    def __init__(self, model_name: str, model_config: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        cfg = _normalize_fno_config(model_config)
        self.backbone = build_backbone(model_name, model_config, extra_in_channels=int(cfg.raw_in_consts))

    def forward(self, x: torch.Tensor, *, delta_t: torch.Tensor) -> torch.Tensor:
        consts = broadcast_const_channels(delta_t, tuple(x.shape[2:]))
        return self.backbone(torch.cat([x, consts], dim=1))


class DimTimeModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        model_config: Mapping[str, Any] | None = None,
        *,
        dimtime_config: Mapping[str, Any] | DimTimeConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = _normalize_dimtime_config(dimtime_config)
        fno_cfg = _normalize_fno_config(model_config)
        self.time_scale_exponent = float(cfg.time_scale_exponent)
        self.use_time_input = bool(cfg.use_time_input)
        self.characteristic = SimilarityCharacteristicExtractor(
            field_scale_exponent=float(cfg.field_scale_exponent),
            input_channel_scale_exponents=tuple(cfg.input_channel_scale_exponents),
        )
        extra_in_channels = int(fno_cfg.raw_in_consts) if self.use_time_input else 0
        self.backbone = build_backbone(model_name, model_config, extra_in_channels=extra_in_channels)

    def _reshape_scale(self, scale: torch.Tensor, ndim: int) -> torch.Tensor:
        return scale.view(scale.shape[0], 1, *([1] * (ndim - 2)))

    def _reshape_channel_scale(self, scale: torch.Tensor, ndim: int) -> torch.Tensor:
        return scale.view(scale.shape[0], scale.shape[1], *([1] * (ndim - 2)))

    def time_factor(self, consts: torch.Tensor) -> torch.Tensor:
        scale = consts[:, 0:1]
        return torch.pow(torch.clamp(scale, min=1.0e-12), self.time_scale_exponent)

    def forward_canonical(
        self,
        x: torch.Tensor,
        *,
        delta_t: torch.Tensor,
        consts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        characteristic_scale = self.characteristic(x, consts=consts)
        if characteristic_scale.ndim == 2 and characteristic_scale.shape[1] == 1:
            x_star = x / torch.clamp(self._reshape_scale(characteristic_scale, x.ndim), min=1.0e-12)
        else:
            x_star = x / torch.clamp(self._reshape_channel_scale(characteristic_scale, x.ndim), min=1.0e-12)
        delta_t_star = delta_t / torch.clamp(self.time_factor(consts), min=1.0e-12)
        if self.use_time_input:
            t_channels = broadcast_const_channels(delta_t_star, tuple(x_star.shape[2:]))
            y_star = self.backbone(torch.cat([x_star, t_channels], dim=1))
        else:
            y_star = self.backbone(x_star)
        return y_star, characteristic_scale

    def forward(self, x: torch.Tensor, *, delta_t: torch.Tensor, consts: torch.Tensor) -> torch.Tensor:
        y_star, characteristic_scale = self.forward_canonical(x, delta_t=delta_t, consts=consts)
        if characteristic_scale.ndim == 2 and characteristic_scale.shape[1] == 1:
            return y_star * self._reshape_scale(characteristic_scale, y_star.ndim)
        output_scale = characteristic_scale[:, 0:1]
        return y_star * self._reshape_scale(output_scale, y_star.ndim)


class CanonicalBaselineModel(DimTimeModel):
    def __init__(
        self,
        model_name: str,
        model_config: Mapping[str, Any] | None = None,
        *,
        dimtime_config: Mapping[str, Any] | DimTimeConfig | None = None,
    ) -> None:
        cfg = _normalize_dimtime_config(dimtime_config)
        if cfg.use_time_input:
            raise ValueError(
                "CanonicalBaselineModel is defined without time concatenation; "
                "set model.dimtime.use_time_input=false."
            )
        super().__init__(
            model_name,
            model_config,
            dimtime_config=replace(cfg, use_time_input=False),
        )


class DimTimeSingleModel(DimTimeModel):
    def __init__(
        self,
        model_name: str,
        model_config: Mapping[str, Any] | None = None,
        *,
        dimtime_config: Mapping[str, Any] | DimTimeConfig | None = None,
    ) -> None:
        super().__init__(model_name, model_config, dimtime_config=dimtime_config)
        cfg = _normalize_dimtime_config(dimtime_config)
        self.reference_delta_t = float(cfg.reference_delta_t)
        if self.reference_delta_t <= 0.0:
            raise ValueError(f"DimTimeSingleModel requires positive reference_delta_t, got {self.reference_delta_t}.")
        if abs(self.time_scale_exponent) < 1.0e-12:
            raise ValueError("DimTimeSingleModel requires non-zero time_scale_exponent.")

    def query_scale(self, delta_t: torch.Tensor) -> torch.Tensor:
        ratio = delta_t / self.reference_delta_t
        exponent = 1.0 / self.time_scale_exponent
        return torch.pow(torch.clamp(ratio, min=1.0e-12), exponent)

    def forward_canonical(
        self,
        x: torch.Tensor,
        *,
        delta_t: torch.Tensor,
        consts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del consts
        query_scale = self.query_scale(delta_t)
        characteristic_scale = self.characteristic(x, consts=query_scale)
        if characteristic_scale.ndim == 2 and characteristic_scale.shape[1] == 1:
            x_star = x / torch.clamp(self._reshape_scale(characteristic_scale, x.ndim), min=1.0e-12)
        else:
            x_star = x / torch.clamp(self._reshape_channel_scale(characteristic_scale, x.ndim), min=1.0e-12)
        delta_t_star = delta_t / torch.clamp(self.time_factor(query_scale), min=1.0e-12)
        if self.use_time_input:
            t_channels = broadcast_const_channels(delta_t_star, tuple(x_star.shape[2:]))
            y_star = self.backbone(torch.cat([x_star, t_channels], dim=1))
        else:
            y_star = self.backbone(x_star)
        return y_star, characteristic_scale


def build_model(
    kind: str,
    model_name: str,
    model_config: Mapping[str, Any] | None = None,
    *,
    dimtime_config: Mapping[str, Any] | DimTimeConfig | None = None,
) -> nn.Module:
    key = str(kind).strip().lower().replace("-", "").replace("_", "")
    if key == "timeconcat":
        return TimeConcatModel(model_name, model_config)
    if key == "dimtime":
        return DimTimeModel(model_name, model_config, dimtime_config=dimtime_config)
    if key == "dimtimesingle":
        return DimTimeSingleModel(model_name, model_config, dimtime_config=dimtime_config)
    if key == "canonicalbaseline":
        return CanonicalBaselineModel(model_name, model_config, dimtime_config=dimtime_config)
    raise ValueError(f"Unsupported model kind: {kind}")
