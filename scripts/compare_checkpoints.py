from __future__ import annotations

import argparse
import os
import math
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, load_yaml, resolve_project_path

ensure_project_imports()

from train import (
    NPYDirectoryTimeDataset,
    NPZTimeDataset,
    build_model_from_task,
    infer_feature_dims,
    run_model,
    trajectory_rel_l2,
)


def _resolve_checkpoint_path(path: Path) -> tuple[Path, Path]:
    resolved = resolve_project_path(path)
    if resolved.is_file():
        return resolved.resolve(), resolved.resolve().parent

    if not resolved.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {resolved}")

    direct_candidates = [resolved / "best.pt", resolved / "latest.pt"]
    for candidate in direct_candidates:
        if candidate.exists():
            real_candidate = candidate.resolve()
            return real_candidate, real_candidate.parent

    latest_dir = resolved / "latest"
    if latest_dir.exists():
        return _resolve_checkpoint_path(latest_dir)

    raise FileNotFoundError(
        f"Could not find checkpoint artifact under {resolved}. "
        "Expected a checkpoint file, a run directory containing best.pt/latest.pt, or an output root containing latest/."
    )


def _load_task_config(run_dir: Path, checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    if checkpoint_path.name == "latest.pt":
        raw = torch.load(checkpoint_path, map_location=device)
        if isinstance(raw, dict) and "task_config" in raw:
            task_config = raw["task_config"]
            if isinstance(task_config, dict):
                return dict(task_config)

    config_snapshot_path = run_dir / "config.snapshot.yaml"
    if config_snapshot_path.exists():
        loaded = load_yaml(config_snapshot_path)
        if isinstance(loaded, dict):
            return dict(loaded)

    run_info_path = run_dir / "run_info.yaml"
    if run_info_path.exists():
        run_info = load_yaml(run_info_path)
        config_path = None
        if isinstance(run_info, dict):
            config_path = run_info.get("config_path")
        if config_path:
            loaded = load_yaml(config_path)
            if isinstance(loaded, dict):
                return dict(loaded)

    raise FileNotFoundError(
        f"Could not recover task config for {checkpoint_path}. "
        "Expected task_config inside latest.pt, config.snapshot.yaml, or run_info.yaml."
    )


def _load_model_state(checkpoint_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    raw = torch.load(checkpoint_path, map_location=device)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        if not isinstance(state_dict, dict):
            raise TypeError(f"Invalid model_state_dict in checkpoint: {checkpoint_path}")
        return state_dict
    if not isinstance(raw, dict):
        raise TypeError(f"Unsupported checkpoint payload: {checkpoint_path}")
    return raw


def _dataset_split_path(task_config: dict[str, Any], split_key: str) -> Path:
    task_section = dict(task_config["task"])
    dataset_cfg = dict(task_section["dataset"])
    return resolve_project_path(dataset_cfg["root"]) / str(dataset_cfg[split_key])


def _build_base_test_dataset(task_config: dict[str, Any]) -> torch.utils.data.Dataset:
    test_path = _dataset_split_path(task_config, "test_file")
    if test_path.is_dir():
        return NPYDirectoryTimeDataset(test_path)
    return NPZTimeDataset(test_path)


def _build_model(task_config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, int], str]:
    task_section = dict(task_config["task"])
    train_path = _dataset_split_path(task_config, "train_file")
    feature_dims = infer_feature_dims(train_path)
    model = build_model_from_task(task_section, train_path).to(device)
    model.load_state_dict(_load_model_state(checkpoint_path, device))
    model.eval()
    model_kind = str(task_section["model"]["kind"])
    return model, feature_dims, model_kind


def _normalize_sample_index(index: int, size: int) -> int:
    if size <= 0:
        raise ValueError("Dataset is empty.")
    if index < 0:
        index = size + index
    if index < 0 or index >= size:
        raise IndexError(f"Sample index {index} is out of range for dataset of size {size}.")
    return index


def _normalize_horizon_index(index: int, horizon_count: int) -> int:
    if horizon_count <= 0:
        raise ValueError("No horizons available.")
    if index < 0:
        index = horizon_count + index
    if index < 0 or index >= horizon_count:
        raise IndexError(f"Horizon index {index} is out of range for horizon_count={horizon_count}.")
    return index


def _prepare_batch(sample: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.unsqueeze(0).to(device) for key, value in sample.items()}


def _reshape_sequence(field: torch.Tensor, *, n_dim: int, horizon_count: int, target_field_channels: int) -> torch.Tensor:
    if n_dim == 1:
        if field.ndim != 3:
            raise ValueError(f"Unexpected 1D tensor shape: {tuple(field.shape)}")
        batch_size, merged_channels, width = field.shape
        expected = int(horizon_count) * int(target_field_channels)
        if merged_channels != expected:
            raise ValueError(
                f"Unexpected merged channel count {merged_channels} for horizon_count={horizon_count}, "
                f"target_field_channels={target_field_channels}."
            )
        return field.view(batch_size, int(horizon_count), int(target_field_channels), width)

    if n_dim == 2:
        if field.ndim != 4:
            raise ValueError(f"Unexpected 2D tensor shape: {tuple(field.shape)}")
        batch_size, merged_channels, height, width = field.shape
        expected = int(horizon_count) * int(target_field_channels)
        if merged_channels != expected:
            raise ValueError(
                f"Unexpected merged channel count {merged_channels} for horizon_count={horizon_count}, "
                f"target_field_channels={target_field_channels}."
            )
        return field.view(batch_size, int(horizon_count), int(target_field_channels), height, width)

    raise ValueError(f"Unsupported n_dim: {n_dim}")


def _per_horizon_rel_l2(pred_seq: torch.Tensor, target_seq: torch.Tensor) -> list[float]:
    values: list[float] = []
    for horizon_index in range(pred_seq.shape[0]):
        pred_flat = pred_seq[horizon_index].reshape(1, -1)
        target_flat = target_seq[horizon_index].reshape(1, -1)
        values.append(float(trajectory_rel_l2(pred_flat, target_flat).item()))
    return values


def _derive_label(path: Path, task_config: dict[str, Any]) -> str:
    parts = [part for part in path.parts if part not in {".", ""}]
    if parts:
        last = parts[-1]
        if last == "latest" and len(parts) >= 2:
            return parts[-2]
        if last.endswith(".pt") and len(parts) >= 2:
            return parts[-2]
        return last
    model_cfg = dict(dict(task_config["task"])["model"])
    return f"{str(model_cfg['name']).lower()}_{str(model_cfg['kind'])}"


def _plot_1d(
    *,
    input_field: np.ndarray,
    target: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    error_a: np.ndarray,
    error_b: np.ndarray,
    label_a: str,
    label_b: str,
    target_times: np.ndarray,
    horizon_index: int,
    rel_a: float,
    rel_b: float,
    show_errors: bool,
    title: str,
    output_path: Path,
    dpi: int,
) -> None:
    channel_count = int(target.shape[0])
    columns = 5 if show_errors else 3
    fig, axes = plt.subplots(
        channel_count,
        columns,
        figsize=(4.2 * columns, max(2.8 * channel_count, 3.2)),
        squeeze=False,
        constrained_layout=True,
    )
    x_axis = np.arange(target.shape[-1], dtype=np.int64)
    pred_limit = float(
        np.max(
            np.abs(
                np.concatenate(
                    [
                        target.reshape(-1),
                        pred_a.reshape(-1),
                        pred_b.reshape(-1),
                    ]
                )
            )
        )
    )
    error_limit = float(
        np.max(
            np.abs(
                np.concatenate(
                    [
                        error_a.reshape(-1),
                        error_b.reshape(-1),
                    ]
                )
            )
        )
    )
    pred_limit = max(pred_limit, 1.0e-8)
    error_limit = max(error_limit, 1.0e-8)

    column_titles = [
        "Ground Truth",
        f"{label_a}  relL2={rel_a:.3e}",
        f"{label_b}  relL2={rel_b:.3e}",
    ]
    if show_errors:
        column_titles.extend([f"{label_a} Error", f"{label_b} Error"])

    for row in range(channel_count):
        row_axes = axes[row]
        gt_axis = row_axes[0]
        gt_axis.plot(x_axis, target[row], color="black", linewidth=1.8)
        gt_axis.set_ylim(-pred_limit, pred_limit)

        axis_a = row_axes[1]
        axis_a.plot(x_axis, target[row], color="0.75", linewidth=1.2, linestyle="--")
        axis_a.plot(x_axis, pred_a[row], color="tab:blue", linewidth=1.8)
        axis_a.set_ylim(-pred_limit, pred_limit)

        axis_b = row_axes[2]
        axis_b.plot(x_axis, target[row], color="0.75", linewidth=1.2, linestyle="--")
        axis_b.plot(x_axis, pred_b[row], color="tab:orange", linewidth=1.8)
        axis_b.set_ylim(-pred_limit, pred_limit)

        if show_errors:
            err_axis_a = row_axes[3]
            err_axis_a.axhline(0.0, color="0.7", linewidth=1.0)
            err_axis_a.plot(x_axis, error_a[row], color="tab:red", linewidth=1.6)
            err_axis_a.set_ylim(-error_limit, error_limit)

            err_axis_b = row_axes[4]
            err_axis_b.axhline(0.0, color="0.7", linewidth=1.0)
            err_axis_b.plot(x_axis, error_b[row], color="tab:red", linewidth=1.6)
            err_axis_b.set_ylim(-error_limit, error_limit)

        for column, axis in enumerate(row_axes):
            if row == 0:
                axis.set_title(column_titles[column], fontsize=10)
            axis.grid(True, alpha=0.25, linewidth=0.8)
            axis.set_xlabel("x")
            if row == 0:
                axis.text(
                    0.02,
                    0.96,
                    f"h={horizon_index}  t={target_times[horizon_index]:.4g}",
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2.0},
                )
        row_axes[0].set_ylabel(f"ch {row}")

    fig.suptitle(title, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_2d(
    *,
    target: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    error_a: np.ndarray,
    error_b: np.ndarray,
    label_a: str,
    label_b: str,
    target_times: np.ndarray,
    horizon_index: int,
    rel_a: float,
    rel_b: float,
    show_errors: bool,
    title: str,
    output_path: Path,
    dpi: int,
) -> None:
    channel_count = int(target.shape[0])
    columns = 5 if show_errors else 3
    fig, axes = plt.subplots(
        channel_count,
        columns,
        figsize=(3.6 * columns, max(3.2 * channel_count, 3.8)),
        squeeze=False,
        constrained_layout=True,
    )
    value_limit = float(
        np.max(
            np.abs(
                np.concatenate(
                    [
                        target.reshape(-1),
                        pred_a.reshape(-1),
                        pred_b.reshape(-1),
                    ]
                )
            )
        )
    )
    error_limit = float(
        np.max(
            np.abs(
                np.concatenate(
                    [
                        error_a.reshape(-1),
                        error_b.reshape(-1),
                    ]
                )
            )
        )
    )
    value_limit = max(value_limit, 1.0e-8)
    error_limit = max(error_limit, 1.0e-8)

    column_titles = [
        "Ground Truth",
        f"{label_a}  relL2={rel_a:.3e}",
        f"{label_b}  relL2={rel_b:.3e}",
    ]
    if show_errors:
        column_titles.extend([f"{label_a} Error", f"{label_b} Error"])

    for row in range(channel_count):
        panels = [target[row], pred_a[row], pred_b[row]]
        if show_errors:
            panels.extend([error_a[row], error_b[row]])

        for column, axis in enumerate(axes[row]):
            if column < 3:
                image = axis.imshow(panels[column], cmap="RdBu_r", vmin=-value_limit, vmax=value_limit, origin="lower")
            else:
                image = axis.imshow(panels[column], cmap="RdBu_r", vmin=-error_limit, vmax=error_limit, origin="lower")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(column_titles[column], fontsize=10)
                axis.text(
                    0.02,
                    0.96,
                    f"h={horizon_index}  t={target_times[horizon_index]:.4g}",
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 2.0},
                )
            if column == 0:
                axis.set_ylabel(f"ch {row}", fontsize=10)
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=12)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare two checkpoints on the same base test sample and render a single qualitative figure "
            "with ground truth, both predictions, and optional error panels."
        )
    )
    parser.add_argument("--checkpoint-a", type=Path, required=True, help="Checkpoint file or directory for model A.")
    parser.add_argument("--checkpoint-b", type=Path, required=True, help="Checkpoint file or directory for model B.")
    parser.add_argument("--label-a", type=str, default="", help="Optional display label for model A.")
    parser.add_argument("--label-b", type=str, default="", help="Optional display label for model B.")
    parser.add_argument("--sample-index", type=int, default=0, help="Base test-sample index. Negative values count from the end.")
    parser.add_argument("--horizon", type=int, default=-1, help="Horizon index to visualize. Default: -1 (last horizon).")
    parser.add_argument("--hide-errors", action="store_true", help="Do not render the two error panels.")
    parser.add_argument("--output", type=Path, required=True, help="Output image path.")
    parser.add_argument("--dpi", type=int, default=180, help="Figure DPI.")
    parser.add_argument("--device", type=str, default="", help="Torch device override, e.g. cpu or cuda:0.")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_a_path, run_dir_a = _resolve_checkpoint_path(args.checkpoint_a)
    checkpoint_b_path, run_dir_b = _resolve_checkpoint_path(args.checkpoint_b)

    task_config_a = _load_task_config(run_dir_a, checkpoint_a_path, device)
    task_config_b = _load_task_config(run_dir_b, checkpoint_b_path, device)
    task_a = dict(task_config_a["task"])
    task_b = dict(task_config_b["task"])

    test_path_a = _dataset_split_path(task_config_a, "test_file").resolve()
    test_path_b = _dataset_split_path(task_config_b, "test_file").resolve()
    if test_path_a != test_path_b:
        raise ValueError(
            f"Checkpoint datasets do not match:\n"
            f"  A: {test_path_a}\n"
            f"  B: {test_path_b}\n"
            "Use checkpoints trained on the same dataset."
        )

    train_path_a = _dataset_split_path(task_config_a, "train_file")
    train_path_b = _dataset_split_path(task_config_b, "train_file")
    feature_dims_a = infer_feature_dims(train_path_a)
    feature_dims_b = infer_feature_dims(train_path_b)
    for key in ("n_dim", "horizon_count", "target_field_channels", "out_channels"):
        if int(feature_dims_a[key]) != int(feature_dims_b[key]):
            raise ValueError(f"Feature mismatch for {key}: A={feature_dims_a[key]} vs B={feature_dims_b[key]}")

    dataset = _build_base_test_dataset(task_config_a)
    sample_index = _normalize_sample_index(args.sample_index, len(dataset))
    sample = dataset[sample_index]
    batch = _prepare_batch(sample, device)

    model_a, _, model_kind_a = _build_model(task_config_a, checkpoint_a_path, device)
    model_b, _, model_kind_b = _build_model(task_config_b, checkpoint_b_path, device)

    with torch.no_grad():
        pred_a = run_model(model_a, batch, model_kind_a).detach().cpu()
        pred_b = run_model(model_b, batch, model_kind_b).detach().cpu()
    target = batch["y"].detach().cpu()

    n_dim = int(feature_dims_a["n_dim"])
    horizon_count = int(feature_dims_a["horizon_count"])
    target_field_channels = int(feature_dims_a["target_field_channels"])
    horizon_index = _normalize_horizon_index(args.horizon, horizon_count)

    pred_seq_a = _reshape_sequence(pred_a, n_dim=n_dim, horizon_count=horizon_count, target_field_channels=target_field_channels)[0]
    pred_seq_b = _reshape_sequence(pred_b, n_dim=n_dim, horizon_count=horizon_count, target_field_channels=target_field_channels)[0]
    target_seq = _reshape_sequence(target, n_dim=n_dim, horizon_count=horizon_count, target_field_channels=target_field_channels)[0]

    rel_by_horizon_a = _per_horizon_rel_l2(pred_seq_a, target_seq)
    rel_by_horizon_b = _per_horizon_rel_l2(pred_seq_b, target_seq)
    full_rel_a = float(trajectory_rel_l2(pred_a.reshape(1, -1), target.reshape(1, -1)).item())
    full_rel_b = float(trajectory_rel_l2(pred_b.reshape(1, -1), target.reshape(1, -1)).item())

    target_selected = target_seq[horizon_index].numpy()
    pred_selected_a = pred_seq_a[horizon_index].numpy()
    pred_selected_b = pred_seq_b[horizon_index].numpy()
    error_selected_a = pred_selected_a - target_selected
    error_selected_b = pred_selected_b - target_selected
    input_field = batch["x"].detach().cpu()[0].numpy()
    target_times = batch["target_t"].detach().cpu()[0].numpy()
    label_a = args.label_a.strip() or _derive_label(args.checkpoint_a, task_config_a)
    label_b = args.label_b.strip() or _derive_label(args.checkpoint_b, task_config_b)

    title = (
        f"{task_a['name']}  sample={sample_index}  horizon={horizon_index}/{horizon_count - 1}  "
        f"traj={int(sample['traj_index'])}  anchor={int(sample['anchor_index'])}  local={int(sample['local_index'])}\n"
        f"{label_a}: full relL2={full_rel_a:.3e} | {label_b}: full relL2={full_rel_b:.3e}"
    )

    output_path = resolve_project_path(args.output)
    if n_dim == 1:
        _plot_1d(
            input_field=input_field,
            target=target_selected,
            pred_a=pred_selected_a,
            pred_b=pred_selected_b,
            error_a=error_selected_a,
            error_b=error_selected_b,
            label_a=label_a,
            label_b=label_b,
            target_times=target_times,
            horizon_index=horizon_index,
            rel_a=rel_by_horizon_a[horizon_index],
            rel_b=rel_by_horizon_b[horizon_index],
            show_errors=not args.hide_errors,
            title=title,
            output_path=output_path,
            dpi=int(args.dpi),
        )
    else:
        _plot_2d(
            target=target_selected,
            pred_a=pred_selected_a,
            pred_b=pred_selected_b,
            error_a=error_selected_a,
            error_b=error_selected_b,
            label_a=label_a,
            label_b=label_b,
            target_times=target_times,
            horizon_index=horizon_index,
            rel_a=rel_by_horizon_a[horizon_index],
            rel_b=rel_by_horizon_b[horizon_index],
            show_errors=not args.hide_errors,
            title=title,
            output_path=output_path,
            dpi=int(args.dpi),
        )

    print(f"Saved comparison figure to {output_path}")
    print(f"checkpoint_a={checkpoint_a_path}")
    print(f"checkpoint_b={checkpoint_b_path}")
    print(f"sample_index={sample_index}")
    print(f"horizon_index={horizon_index}")
    print(f"{label_a}_full_rel_l2={full_rel_a:.6e}")
    print(f"{label_b}_full_rel_l2={full_rel_b:.6e}")
    print(f"{label_a}_horizon_rel_l2={rel_by_horizon_a[horizon_index]:.6e}")
    print(f"{label_b}_horizon_rel_l2={rel_by_horizon_b[horizon_index]:.6e}")


if __name__ == "__main__":
    main()
