from __future__ import annotations

import argparse
import copy
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import build_scheduler, build_train_loss, ensure_project_imports, load_yaml, resolve_project_path, write_yaml

ensure_project_imports()

from models.time_fno import build_model
from scripts.build_augmented_dataset import infer_param_keys, scale_params


class NPZTimeDataset(Dataset):
    def __init__(self, path: Path) -> None:
        raw = np.load(path)
        self.x = raw["x"].astype(np.float32)
        self.y = raw["y"].astype(np.float32)
        self.delta_t = raw["delta_t"].astype(np.float32)
        self.anchor_t = raw["anchor_t"].astype(np.float32)
        self.target_t = raw["target_t"].astype(np.float32)
        self.consts = raw["consts"].astype(np.float32)
        self.params = raw["params"].astype(np.float32)
        self.x_coordinate = raw["x_coordinate"].astype(np.float32) if "x_coordinate" in raw.files else None
        self.indices = raw["indices"].astype(np.int64)
        self.source_scale_index = raw["source_scale_index"].astype(np.int64)
        self.traj_index = raw["traj_index"].astype(np.int64)
        self.anchor_index = raw["anchor_index"].astype(np.int64)
        self.local_index = raw["local_index"].astype(np.int64)

    @staticmethod
    def _format_input(field: np.ndarray) -> np.ndarray:
        if field.ndim == 1:
            return field[None, ...].astype(np.float32)
        if field.ndim == 2:
            return field[None, ...].astype(np.float32)
        if field.ndim == 3:
            return np.transpose(field, (2, 0, 1)).astype(np.float32)
        raise ValueError(f"Unsupported input field rank: {field.shape}")

    @staticmethod
    def _format_target(field: np.ndarray) -> np.ndarray:
        if field.ndim == 2:
            return field.astype(np.float32)
        if field.ndim == 3:
            return field.astype(np.float32)
        if field.ndim == 4:
            field = np.transpose(field, (0, 3, 1, 2))
            return field.reshape(field.shape[0] * field.shape[1], field.shape[2], field.shape[3]).astype(np.float32)
        raise ValueError(f"Unsupported target field rank: {field.shape}")

    @staticmethod
    def _format_target_step(field: np.ndarray) -> np.ndarray:
        if field.ndim == 1:
            return field[None, ...].astype(np.float32)
        if field.ndim == 2:
            return field[None, ...].astype(np.float32)
        if field.ndim == 3:
            return np.transpose(field, (2, 0, 1)).astype(np.float32)
        raise ValueError(f"Unsupported single-step target field rank: {field.shape}")

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "x": torch.from_numpy(self._format_input(self.x[index])),
            "y": torch.from_numpy(self._format_target(self.y[index])),
            "delta_t": torch.from_numpy(self.delta_t[index]),
            "anchor_t": torch.from_numpy(self.anchor_t[index]),
            "target_t": torch.from_numpy(self.target_t[index]),
            "consts": torch.from_numpy(self.consts[index]),
            "params": torch.from_numpy(self.params[index]),
            "indices": torch.tensor(self.indices[index], dtype=torch.int64),
            "source_scale_index": torch.tensor(self.source_scale_index[index], dtype=torch.int64),
            "traj_index": torch.tensor(self.traj_index[index], dtype=torch.int64),
            "anchor_index": torch.tensor(self.anchor_index[index], dtype=torch.int64),
            "local_index": torch.tensor(self.local_index[index], dtype=torch.int64),
        }
        if self.x_coordinate is not None:
            item["x_coordinate"] = torch.from_numpy(self.x_coordinate[index])
        return item


class NPYDirectoryTimeDataset(Dataset):
    def __init__(self, path: Path) -> None:
        self.root = path
        self.x = np.load(self.root / "x.npy", mmap_mode="r")
        self.y = np.load(self.root / "y.npy", mmap_mode="r")
        self.delta_t = np.load(self.root / "delta_t.npy", mmap_mode="r")
        self.anchor_t = np.load(self.root / "anchor_t.npy", mmap_mode="r")
        self.target_t = np.load(self.root / "target_t.npy", mmap_mode="r")
        self.consts = np.load(self.root / "consts.npy", mmap_mode="r")
        self.params = np.load(self.root / "params.npy", mmap_mode="r")
        self.indices = np.load(self.root / "indices.npy", mmap_mode="r")
        self.source_scale_index = np.load(self.root / "source_scale_index.npy", mmap_mode="r")
        self.traj_index = np.load(self.root / "traj_index.npy", mmap_mode="r")
        self.anchor_index = np.load(self.root / "anchor_index.npy", mmap_mode="r")
        self.local_index = np.load(self.root / "local_index.npy", mmap_mode="r")
        x_coordinate_path = self.root / "x_coordinate.npy"
        self.x_coordinate = np.load(x_coordinate_path, mmap_mode="r") if x_coordinate_path.exists() else None

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            "x": torch.from_numpy(NPZTimeDataset._format_input(np.asarray(self.x[index], dtype=np.float32))),
            "y": torch.from_numpy(NPZTimeDataset._format_target(np.asarray(self.y[index], dtype=np.float32))),
            "delta_t": torch.from_numpy(np.asarray(self.delta_t[index], dtype=np.float32)),
            "anchor_t": torch.from_numpy(np.asarray(self.anchor_t[index], dtype=np.float32)),
            "target_t": torch.from_numpy(np.asarray(self.target_t[index], dtype=np.float32)),
            "consts": torch.from_numpy(np.asarray(self.consts[index], dtype=np.float32)),
            "params": torch.from_numpy(np.asarray(self.params[index], dtype=np.float32)),
            "indices": torch.tensor(int(self.indices[index]), dtype=torch.int64),
            "source_scale_index": torch.tensor(int(self.source_scale_index[index]), dtype=torch.int64),
            "traj_index": torch.tensor(int(self.traj_index[index]), dtype=torch.int64),
            "anchor_index": torch.tensor(int(self.anchor_index[index]), dtype=torch.int64),
            "local_index": torch.tensor(int(self.local_index[index]), dtype=torch.int64),
        }
        if self.x_coordinate is not None:
            item["x_coordinate"] = torch.from_numpy(np.asarray(self.x_coordinate[index], dtype=np.float32))
        return item


class OnTheFlyAugmentDataset(Dataset):
    def __init__(
        self,
        base: Dataset,
        *,
        augment_scales: list[float],
        task_config_path: Path,
    ) -> None:
        self.base = base
        self.augment_scales = [float(x) for x in augment_scales]
        task_config = load_yaml(task_config_path)
        scaling_rule = dict(task_config["scaling_rule"])
        self.param_keys = infer_param_keys(task_config)
        self.task_family = str(task_config["task"]["family"])
        self.field_scale_exponent = float(scaling_rule.get("field_scale_exponent", 0.0))
        self.time_scale_exponent = float(scaling_rule.get("time_scale_exponent", 1.0))
        self.parameter_scale = dict(scaling_rule.get("parameter_scale", {}))
        self.input_channel_scale_exponents = [float(x) for x in scaling_rule.get("input_channel_scale_exponents", [])]

    def _scale_input_channels(self, x: torch.Tensor, scale: float) -> torch.Tensor:
        if not self.input_channel_scale_exponents:
            return x * float(scale) ** self.field_scale_exponent
        if x.shape[0] != len(self.input_channel_scale_exponents):
            raise ValueError(
                f"Input channel mismatch: dataset item has {x.shape[0]} channels but "
                f"{len(self.input_channel_scale_exponents)} exponents were configured."
            )
        factors = torch.tensor(
            [float(scale) ** exponent for exponent in self.input_channel_scale_exponents],
            dtype=torch.float32,
        ).view(-1, *([1] * (x.ndim - 1)))
        return x * factors.to(x.device)

    def __len__(self) -> int:
        return len(self.base) * len(self.augment_scales)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        base_index = index // len(self.augment_scales)
        scale = self.augment_scales[index % len(self.augment_scales)]
        item = self.base[base_index]

        field_factor = float(scale) ** self.field_scale_exponent
        time_factor = float(scale) ** self.time_scale_exponent
        scaled_params = scale_params(
            item["params"].numpy(),
            param_keys=self.param_keys,
            parameter_scale=self.parameter_scale,
            scale=float(scale),
        )

        item["x"] = self._scale_input_channels(item["x"], float(scale))
        item["y"] = item["y"] * field_factor
        item["delta_t"] = item["delta_t"] * time_factor
        item["anchor_t"] = item["anchor_t"] * time_factor
        item["target_t"] = item["target_t"] * time_factor
        item["consts"] = torch.tensor([scale], dtype=torch.float32)
        item["params"] = torch.from_numpy(scaled_params.astype(np.float32))
        item["indices"] = torch.tensor(index, dtype=torch.int64)
        item["source_scale_index"] = torch.tensor(0 if abs(scale - 1.0) < 1.0e-8 else -1, dtype=torch.int64)
        item["view_scale"] = torch.tensor([scale], dtype=torch.float32)
        item["is_transformed"] = torch.tensor(0 if abs(scale - 1.0) < 1.0e-8 else 1, dtype=torch.int64)
        return item


class SingleHorizonDataset(Dataset):
    def __init__(self, base: Any) -> None:
        self.base = base
        if getattr(self.base, "delta_t", None) is None or np.ndim(self.base.delta_t) != 2:
            raise ValueError("SingleHorizonDataset expects base.delta_t with shape [N, H].")
        self.horizon_count = int(self.base.delta_t.shape[1])
        if self.horizon_count <= 0:
            raise ValueError("SingleHorizonDataset requires at least one horizon.")

    def __len__(self) -> int:
        return len(self.base) * self.horizon_count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        base_index = index // self.horizon_count
        horizon_index = index % self.horizon_count
        item = dict(self.base[base_index])

        raw_target = np.asarray(self.base.y[base_index][horizon_index], dtype=np.float32)
        raw_delta_t = float(np.asarray(self.base.delta_t[base_index][horizon_index], dtype=np.float32))
        raw_target_t = float(np.asarray(self.base.target_t[base_index][horizon_index], dtype=np.float32))

        item["y"] = torch.from_numpy(NPZTimeDataset._format_target_step(raw_target))
        item["delta_t"] = torch.tensor([raw_delta_t], dtype=torch.float32)
        item["target_t"] = torch.tensor([raw_target_t], dtype=torch.float32)
        item["horizon_index"] = torch.tensor(horizon_index, dtype=torch.int64)
        return item


def collate_batch(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, list[torch.Tensor]] = {}
    for item in items:
        for key, value in item.items():
            out.setdefault(key, []).append(value)
    return {key: torch.stack(values, dim=0) for key, values in out.items()}


def _normalize_target_mode(dataset_cfg: dict[str, Any]) -> str:
    value = str(dataset_cfg.get("target_mode", "multi_horizon")).strip().lower()
    return value.replace("-", "_")


def _use_single_horizon_targets(dataset_cfg: dict[str, Any]) -> bool:
    return _normalize_target_mode(dataset_cfg) in {"single_horizon", "per_horizon", "single"}


def infer_feature_dims(dataset_path: Path) -> dict[str, int]:
    if dataset_path.is_dir():
        x = np.load(dataset_path / "x.npy", mmap_mode="r")
        y = np.load(dataset_path / "y.npy", mmap_mode="r")
        consts = np.load(dataset_path / "consts.npy", mmap_mode="r")
        params = np.load(dataset_path / "params.npy", mmap_mode="r")
    else:
        raw = np.load(dataset_path)
        x = raw["x"]
        y = raw["y"]
        consts = raw["consts"]
        params = raw["params"]
    if x.ndim == 2:
        n_dim = 1
        field_channels = 1
    elif x.ndim == 3:
        n_dim = 2
        field_channels = 1
    elif x.ndim == 4:
        n_dim = 2
        field_channels = int(x.shape[-1])
    else:
        raise ValueError(f"Unsupported raw x shape: {x.shape}")
    if y.ndim == 3:
        target_field_channels = 1
    elif y.ndim == 4:
        target_field_channels = 1
    elif y.ndim == 5:
        target_field_channels = int(y.shape[-1])
    else:
        raise ValueError(f"Unsupported raw y shape: {y.shape}")
    return {
        "n_dim": int(n_dim),
        "field_channels": int(field_channels),
        "space_size": int(np.prod(x.shape[1:])),
        "horizon_count": int(y.shape[1]),
        "const_dim": int(consts.shape[1]),
        "param_dim": int(params.shape[1]),
        "out_channels": int(y.shape[1] * target_field_channels),
        "target_field_channels": int(target_field_channels),
    }


def infer_scaling(dataset_config_path: Path) -> tuple[str, float, float]:
    raw = load_yaml(dataset_config_path)
    task_family = str(raw["task"]["family"])
    scaling_rule = dict(raw["scaling_rule"])
    field_scale_exponent = float(scaling_rule.get("field_scale_exponent", 0.0))
    time_scale_exponent = float(scaling_rule.get("time_scale_exponent", 1.0))
    return task_family, field_scale_exponent, time_scale_exponent


def infer_reference_delta_t(train_path: Path) -> float:
    dataset_root = train_path.parent
    task_config_path = dataset_root / "task_config.yaml"
    metadata_path = dataset_root / "metadata.yaml"
    if task_config_path.exists() and metadata_path.exists():
        task_cfg = load_yaml(task_config_path)
        metadata = load_yaml(metadata_path)
        physics = dict(task_cfg.get("physics", {}))
        raw_data = dict(task_cfg.get("raw_data", {}))
        scaling_rule = dict(task_cfg.get("scaling_rule", {}))
        dimtime_meta = dict(metadata.get("dimtime", {}))
        horizons = [int(x) for x in dimtime_meta.get("horizons", [])]
        dt_save = float(physics.get("dt_save", 0.0))
        time_stride = int(raw_data.get("time_stride", 1))
        base_scale = float(scaling_rule.get("base_scale", 1.0))
        time_scale_exponent = float(scaling_rule.get("time_scale_exponent", 1.0))
        if dt_save > 0.0 and horizons:
            return float(dt_save * time_stride * min(horizons) * (base_scale ** time_scale_exponent))

    if train_path.is_dir():
        delta_t = np.load(train_path / "delta_t.npy", mmap_mode="r")
    else:
        raw = np.load(train_path)
        delta_t = raw["delta_t"]
    if delta_t.ndim == 2:
        return float(np.median(delta_t[:, 0]))
    raise ValueError(f"Unable to infer reference delta_t from shape {delta_t.shape}.")


def build_dataset(
    npz_path: Path,
    *,
    task_cfg: dict[str, Any],
) -> Dataset:
    if npz_path.is_dir():
        base = NPYDirectoryTimeDataset(npz_path)
    else:
        base = NPZTimeDataset(npz_path)
    dataset_cfg = dict(task_cfg["dataset"])
    if _use_single_horizon_targets(dataset_cfg):
        base = SingleHorizonDataset(base)
    augment_scales = [float(x) for x in dataset_cfg.get("augment_scales", [])]
    augment_on_the_fly = bool(dataset_cfg.get("augment_on_the_fly", False))
    if augment_on_the_fly and augment_scales:
        task_config_path = resolve_project_path(dataset_cfg["config"])
        return OnTheFlyAugmentDataset(base, augment_scales=augment_scales, task_config_path=task_config_path)
    return base


def adapt_feature_dims(feature_dims: dict[str, int], task_cfg: dict[str, Any]) -> dict[str, int]:
    adapted = dict(feature_dims)
    dataset_cfg = dict(task_cfg["dataset"])
    if _use_single_horizon_targets(dataset_cfg):
        adapted["horizon_count"] = 1
        adapted["out_channels"] = int(adapted["target_field_channels"])
    return adapted


def prepare_model_config(
    task_cfg: dict[str, Any],
    feature_dims: dict[str, int],
    *,
    train_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_section = dict(task_cfg["model"])
    model_cfg = dict(model_section.get("config", {}))
    dim_cfg = dict(model_section.get("dimtime", {}))
    dataset_config_path = resolve_project_path(task_cfg["dataset"]["config"])
    task_family, field_scale_exponent, time_scale_exponent = infer_scaling(dataset_config_path)
    dataset_task_cfg = load_yaml(dataset_config_path)
    scaling_rule = dict(dataset_task_cfg["scaling_rule"])

    model_cfg["n_dim"] = int(feature_dims["n_dim"])
    model_cfg["raw_in_channels"] = int(feature_dims["field_channels"])
    model_cfg["raw_in_consts"] = int(feature_dims["horizon_count"])
    model_cfg["num_consts"] = int(feature_dims["horizon_count"])
    model_cfg["out_channels"] = int(feature_dims["out_channels"])

    dim_cfg["task_family"] = task_family
    dim_cfg["field_scale_exponent"] = field_scale_exponent
    dim_cfg["time_scale_exponent"] = time_scale_exponent
    dim_cfg["input_channel_scale_exponents"] = tuple(
        float(x) for x in scaling_rule.get("input_channel_scale_exponents", [])
    )
    model_kind = str(model_section.get("kind", "")).strip().lower().replace("-", "").replace("_", "")
    if model_kind == "dimtimesingle":
        if train_path is None:
            raise ValueError("prepare_model_config requires train_path for dimtime_single.")
        dim_cfg["reference_delta_t"] = infer_reference_delta_t(train_path)
    return model_cfg, dim_cfg


def build_model_from_task(task_cfg: dict[str, Any], train_path: Path) -> nn.Module:
    feature_dims = adapt_feature_dims(infer_feature_dims(train_path), task_cfg)
    model_section = dict(task_cfg["model"])
    model_name = str(model_section["name"]).strip()
    canonical_name = str(model_name).strip().upper()
    if canonical_name != "FNO" and int(feature_dims["n_dim"]) != 2:
        raise ValueError(f"Only FNO supports 1D tasks; got model={model_name}, n_dim={feature_dims['n_dim']}.")
    model_cfg, dim_cfg = prepare_model_config(task_cfg, feature_dims, train_path=train_path)
    return build_model(model_section["kind"], model_name, model_cfg, dimtime_config=dim_cfg)


def run_model(model: nn.Module, batch: dict[str, torch.Tensor], model_kind: str) -> torch.Tensor:
    key = str(model_kind).strip().lower().replace("-", "").replace("_", "")
    if key == "timeconcat":
        return model(batch["x"], delta_t=batch["delta_t"])
    if key in {"dimtime", "dimtimesingle", "canonicalbaseline"}:
        return model(batch["x"], delta_t=batch["delta_t"], consts=batch["consts"])
    raise ValueError(f"Unsupported model kind: {model_kind}")


def trajectory_rel_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = (pred - target).reshape(pred.shape[0], -1)
    tgt = target.reshape(target.shape[0], -1)
    return torch.linalg.norm(diff, dim=1) / torch.clamp(torch.linalg.norm(tgt, dim=1), min=1.0e-12)


def evaluate(model: nn.Module, loader: DataLoader, *, device: torch.device, model_kind: str) -> dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_rel_l2 = 0.0
    total_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            pred = run_model(model, batch, model_kind)
            target = batch["y"]
            mse = F.mse_loss(pred, target, reduction="none").reshape(target.shape[0], -1).mean(dim=1)
            rel_l2 = trajectory_rel_l2(pred, target)
            total_mse += float(mse.sum().item())
            total_rel_l2 += float(rel_l2.sum().item())
            total_count += int(target.shape[0])
    return {
        "mse": total_mse / max(total_count, 1),
        "rel_l2": total_rel_l2 / max(total_count, 1),
    }


def _reshape_2d_sequence(
    field: torch.Tensor,
    *,
    horizon_count: int,
    target_field_channels: int,
) -> torch.Tensor:
    batch_size, merged_channels, height, width = field.shape
    expected_channels = int(horizon_count) * int(target_field_channels)
    if merged_channels != expected_channels:
        raise ValueError(
            f"Unexpected 2D output shape {tuple(field.shape)} for horizon_count={horizon_count} "
            f"and target_field_channels={target_field_channels}."
        )
    return field.view(batch_size, int(horizon_count), int(target_field_channels), height, width)


def _apply_red_blue_colormap(panel: torch.Tensor, *, value_limit: float) -> torch.Tensor:
    panel = panel.detach().float()
    limit = max(float(value_limit), 1.0e-12)
    normalized = torch.clamp(panel / limit, min=-1.0, max=1.0)

    red = torch.clamp(normalized, min=0.0, max=1.0)
    blue = torch.clamp(-normalized, min=0.0, max=1.0)
    white_mix = 1.0 - torch.abs(normalized)

    return torch.stack(
        [
            red + white_mix,
            white_mix,
            blue + white_mix,
        ],
        dim=0,
    )


def _build_2d_visualization_image(
    field: torch.Tensor,
    *,
    horizon_count: int,
    target_field_channels: int,
) -> torch.Tensor:
    field_seq = _reshape_2d_sequence(field[:1], horizon_count=horizon_count, target_field_channels=target_field_channels)[0]

    rows: list[torch.Tensor] = []
    for horizon_index in range(field_seq.shape[0]):
        row_panels: list[torch.Tensor] = []
        for channel_index in range(field_seq.shape[1]):
            panel = field_seq[horizon_index, channel_index]
            panel_limit = torch.max(torch.abs(panel)).item()
            row_panels.append(_apply_red_blue_colormap(panel, value_limit=panel_limit))
        rows.append(torch.cat(row_panels, dim=2))
    return torch.cat(rows, dim=1)


def maybe_log_2d_visualization(
    *,
    model: nn.Module,
    loader: DataLoader,
    writer: SummaryWriter,
    epoch: int,
    device: torch.device,
    model_kind: str,
    feature_dims: dict[str, int],
    every_epochs: int,
    task_name: str,
) -> None:
    if every_epochs <= 0:
        return
    if int(feature_dims["n_dim"]) != 2:
        return
    if epoch % every_epochs != 0:
        return

    model.eval()
    with torch.no_grad():
        batch = next(iter(loader))
        batch = {key: value.to(device) for key, value in batch.items()}
        pred = run_model(model, batch, model_kind)
        pred_cpu = pred.detach().cpu()
        target_cpu = batch["y"].detach().cpu()
        error_cpu = pred_cpu - target_cpu
        pred_image = _build_2d_visualization_image(
            pred_cpu,
            horizon_count=int(feature_dims["horizon_count"]),
            target_field_channels=int(feature_dims["target_field_channels"]),
        )
        target_image = _build_2d_visualization_image(
            target_cpu,
            horizon_count=int(feature_dims["horizon_count"]),
            target_field_channels=int(feature_dims["target_field_channels"]),
        )
        error_image = _build_2d_visualization_image(
            error_cpu,
            horizon_count=int(feature_dims["horizon_count"]),
            target_field_channels=int(feature_dims["target_field_channels"]),
        )
        writer.add_image(f"qualitative/{task_name}/prediction", pred_image, global_step=epoch, dataformats="CHW")
        writer.add_image(f"qualitative/{task_name}/ground_truth", target_image, global_step=epoch, dataformats="CHW")
        writer.add_image(f"qualitative/{task_name}/error", error_image, global_step=epoch, dataformats="CHW")


def _sanitize_run_fragment(value: str) -> str:
    keep = []
    for char in str(value).strip():
        if char.isalnum() or char in {"-", "_", "."}:
            keep.append(char)
        else:
            keep.append("_")
    sanitized = "".join(keep).strip("._")
    return sanitized or "unknown"


def _timestamp_string() -> str:
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def _infer_task_name(task_section: dict[str, Any]) -> str:
    dataset_cfg = dict(task_section.get("dataset", {}))
    dataset_config = dataset_cfg.get("config")
    if dataset_config:
        return _sanitize_run_fragment(Path(str(dataset_config)).stem)
    return _sanitize_run_fragment(str(task_section.get("name", "unknown")))


def _resolve_run_root(task_section: dict[str, Any]) -> Path:
    io_cfg = dict(task_section.get("io", {}))
    explicit_output_dir = io_cfg.get("output_dir")
    if explicit_output_dir:
        return resolve_project_path(explicit_output_dir)
    task_name = _infer_task_name(task_section)
    model_name = _sanitize_run_fragment(str(task_section["model"]["name"]).strip().lower())
    method_name = _sanitize_run_fragment(str(task_section["model"]["kind"]))
    return resolve_project_path(Path("runs") / task_name / model_name / method_name)


def _create_run_dir(task_section: dict[str, Any]) -> Path:
    run_root = _resolve_run_root(task_section)
    run_dir = run_root / _timestamp_string()
    suffix = 1
    while run_dir.exists():
        run_dir = run_root / f"{_timestamp_string()}-{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _update_last_run_pointer(run_root: Path, run_dir: Path) -> None:
    write_yaml(run_root / "last_run.yaml", {"run_dir": str(run_dir), "updated_at": datetime.now().astimezone().isoformat()})
    latest_link = run_root / "latest"
    if latest_link.exists() or latest_link.is_symlink():
        latest_link.unlink()
    latest_link.symlink_to(os.path.relpath(run_dir, run_root), target_is_directory=True)


def _build_run_metadata(
    *,
    task_config_path: Path,
    task_cfg: dict[str, Any],
    run_dir: Path,
    resume_from: Path | None,
    existing_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_section = dict(task_cfg["task"])
    optimization = dict(task_section["optimization"])
    dataset_cfg = dict(task_section["dataset"])
    model_cfg = dict(task_section["model"])
    metadata = {
        "task": str(task_section["name"]),
        "run_dir": str(run_dir),
        "created_at": (
            str(existing_metadata.get("created_at"))
            if existing_metadata is not None and existing_metadata.get("created_at") is not None
            else datetime.now().astimezone().isoformat()
        ),
        "config_path": str(task_config_path),
        "dataset_root": str(resolve_project_path(dataset_cfg["root"])),
        "model_name": str(model_cfg["name"]),
        "method": str(model_cfg["kind"]),
        "planned_epochs": int(optimization["epochs"]),
    }
    if resume_from is not None:
        metadata["resumed_at"] = datetime.now().astimezone().isoformat()
        metadata["resume_from"] = str(resume_from)
    elif existing_metadata is not None and existing_metadata.get("resume_from") is not None:
        metadata["resume_from"] = existing_metadata.get("resume_from")
    return metadata


def _save_run_snapshot(
    *,
    task_config_path: Path,
    task_cfg: dict[str, Any],
    run_dir: Path,
    resume_from: Path | None,
) -> None:
    existing_metadata = None
    run_info_path = run_dir / "run_info.yaml"
    if run_info_path.exists():
        loaded = load_yaml(run_info_path)
        if isinstance(loaded, dict):
            existing_metadata = dict(loaded)
    write_yaml(run_dir / "config.snapshot.yaml", task_cfg)
    write_yaml(
        run_info_path,
        _build_run_metadata(
            task_config_path=task_config_path,
            task_cfg=task_cfg,
            run_dir=run_dir,
            resume_from=resume_from,
            existing_metadata=existing_metadata,
        ),
    )


def _build_checkpoint_payload(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_epoch: int,
    best_rel_l2: float,
    history: list[dict[str, float]],
    task_config: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_rel_l2": float(best_rel_l2),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": copy.deepcopy(history),
        "task_config": copy.deepcopy(task_config),
        "run_dir": str(run_dir),
    }
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
        payload["scheduler_class"] = scheduler.__class__.__name__
    return payload


def _save_training_state(
    *,
    run_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_epoch: int,
    best_rel_l2: float,
    history: list[dict[str, float]],
    task_config: dict[str, Any],
    best_record: dict[str, float] | None,
) -> None:
    latest_payload = _build_checkpoint_payload(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        best_epoch=best_epoch,
        best_rel_l2=best_rel_l2,
        history=history,
        task_config=task_config,
        run_dir=run_dir,
    )
    torch.save(latest_payload, run_dir / "latest.pt")
    write_yaml(run_dir / "history.yaml", history)
    if best_record is not None:
        write_yaml(run_dir / "best_metrics.yaml", best_record)


def _load_training_state(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
) -> dict[str, Any]:
    state = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        return {
            "start_epoch": int(state.get("epoch", 0)) + 1,
            "best_epoch": int(state.get("best_epoch", 0)),
            "best_rel_l2": float(state.get("best_rel_l2", math.inf)),
            "history": list(state.get("history", [])),
        }

    model.load_state_dict(state)
    return {
        "start_epoch": 1,
        "best_epoch": 0,
        "best_rel_l2": math.inf,
        "history": [],
    }


def train_one_task(task_config_path: Path, *, resume: Path | None = None) -> Path:
    task_cfg = load_yaml(task_config_path)
    task_section = dict(task_cfg["task"])
    dataset_cfg = dict(task_section["dataset"])
    optimization = dict(task_section["optimization"])
    run_root = _resolve_run_root(task_section)
    run_dir = resolve_project_path(resume) if resume is not None else _create_run_dir(task_section)
    run_dir.mkdir(parents=True, exist_ok=True)
    _update_last_run_pointer(run_root, run_dir)
    _save_run_snapshot(
        task_config_path=task_config_path,
        task_cfg=task_cfg,
        run_dir=run_dir,
        resume_from=resume,
    )

    train_path = resolve_project_path(dataset_cfg["root"]) / str(dataset_cfg["train_file"])
    test_path = resolve_project_path(dataset_cfg["root"]) / str(dataset_cfg["test_file"])
    feature_dims = adapt_feature_dims(infer_feature_dims(train_path), task_section)
    train_set = build_dataset(train_path, task_cfg=task_section)
    test_set = build_dataset(test_path, task_cfg=task_section)

    batch_size = int(optimization["batch_size"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_task(task_section, train_path).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(optimization["lr"]),
        weight_decay=float(optimization["weight_decay"]),
    )
    scheduler = build_scheduler(optimizer, optimization)

    epochs = int(optimization["epochs"])
    train_loss_fn = build_train_loss(optimization.get("train_loss", "rel_l2"))
    model_kind = str(task_section["model"]["kind"])
    early_stopping_patience = int(optimization.get("early_stopping_patience", epochs))
    min_epochs = int(optimization.get("min_epochs", 1))
    grad_clip_norm = float(optimization.get("grad_clip_norm", 0.0))
    tensorboard_dir = run_dir / "tensorboard"
    tensorboard_image_every_epochs = int(task_section["io"].get("tensorboard_image_every_epochs", 0))
    writer = SummaryWriter(log_dir=str(tensorboard_dir))

    best_rel_l2 = math.inf
    best_epoch = 0
    history: list[dict[str, float]] = []
    start_epoch = 1
    if resume is not None:
        latest_checkpoint = run_dir / "latest.pt"
        if not latest_checkpoint.exists():
            raise FileNotFoundError(f"Missing resume checkpoint: {latest_checkpoint}")
        resume_state = _load_training_state(
            latest_checkpoint,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        start_epoch = int(resume_state["start_epoch"])
        best_epoch = int(resume_state["best_epoch"])
        best_rel_l2 = float(resume_state["best_rel_l2"])
        history = list(resume_state["history"])
        print(f"[{task_section['name']}] resume run={run_dir} from epoch={start_epoch}")

    stale_epochs = 0
    if history:
        last_improve_epoch = max(
            (int(record["epoch"]) for record in history if float(record["test_rel_l2"]) <= best_rel_l2 + 1.0e-12),
            default=best_epoch,
        )
        stale_epochs = max(start_epoch - 1 - last_improve_epoch, 0)

    best_record: dict[str, float] | None = None
    best_metrics_path = run_dir / "best_metrics.yaml"
    if best_metrics_path.exists():
        loaded_best = load_yaml(best_metrics_path)
        if isinstance(loaded_best, dict):
            best_record = dict(loaded_best)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        progress = tqdm(
            train_loader,
            desc=f"{task_section['name']} epoch {epoch}/{epochs}",
            unit="batch",
            leave=False,
        )
        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            target = batch["y"]
            pred = run_model(model, batch, model_kind)
            loss = train_loss_fn(pred, target).mean()
            optimizer.zero_grad()
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            total_loss += float(loss.item()) * int(target.shape[0])
            total_count += int(target.shape[0])
            progress.set_postfix(loss=f"{loss.item():.3e}")

        train_loss = total_loss / max(total_count, 1)
        metrics = evaluate(model, test_loader, device=device, model_kind=model_kind)
        record = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "test_mse": metrics["mse"],
            "test_rel_l2": metrics["rel_l2"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/mse", metrics["mse"], epoch)
        writer.add_scalar("eval/rel_l2", metrics["rel_l2"], epoch)
        writer.add_scalar("optim/lr", float(optimizer.param_groups[0]["lr"]), epoch)
        maybe_log_2d_visualization(
            model=model,
            loader=test_loader,
            writer=writer,
            epoch=epoch,
            device=device,
            model_kind=model_kind,
            feature_dims=feature_dims,
            every_epochs=tensorboard_image_every_epochs,
            task_name=str(task_section["name"]),
        )
        print(
            f"[{task_section['name']}] epoch={epoch:04d} "
            f"train_loss={train_loss:.6e} test_mse={metrics['mse']:.6e} "
            f"test_rel_l2={metrics['rel_l2']:.6e} lr={optimizer.param_groups[0]['lr']:.3e}"
        )
        if metrics["rel_l2"] < best_rel_l2:
            best_rel_l2 = metrics["rel_l2"]
            best_epoch = epoch
            stale_epochs = 0
            best_record = dict(record)
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            stale_epochs += 1

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(metrics["rel_l2"])
            else:
                scheduler.step()

        if epoch >= min_epochs and stale_epochs >= early_stopping_patience:
            print(
                f"[{task_section['name']}] early stop at epoch={epoch} "
                f"(best_epoch={best_epoch}, best_rel_l2={best_rel_l2:.6e})"
            )
            _save_training_state(
                run_dir=run_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_epoch=best_epoch,
                best_rel_l2=best_rel_l2,
                history=history,
                task_config=task_cfg,
                best_record=best_record,
            )
            break
        _save_training_state(
            run_dir=run_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_epoch=best_epoch,
            best_rel_l2=best_rel_l2,
            history=history,
            task_config=task_cfg,
            best_record=best_record,
        )

    writer.flush()
    writer.close()
    print(f"[{task_section['name']}] artifacts saved to {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-run", type=Path, default=None)
    args = parser.parse_args()
    train_one_task(resolve_project_path(args.config), resume=args.resume_run)


if __name__ == "__main__":
    main()
