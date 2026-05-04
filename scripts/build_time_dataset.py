from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, load_yaml, resolve_project_path, write_yaml

ensure_project_imports()


def _save_split_directory(split_root: Path, payload: dict[str, np.ndarray]) -> None:
    split_root.mkdir(parents=True, exist_ok=True)
    for key, value in payload.items():
        np.save(split_root / f"{key}.npy", value)


def _requested_scales(cfg: dict[str, Any], selected_scales: list[float] | None) -> list[float]:
    if selected_scales:
        return [float(x) for x in selected_scales]
    return [float(x) for x in cfg["dataset"]["scale_values"]]


def _select_raw_entries(cfg: dict[str, Any], selected_scales: list[float] | None) -> list[dict[str, Any]]:
    wanted = _requested_scales(cfg, selected_scales)
    entries = [dict(x) for x in cfg["raw_data"]["files"]]
    chosen: list[dict[str, Any]] = []
    for scale in wanted:
        matched = [entry for entry in entries if abs(float(entry["scale"]) - float(scale)) < 1.0e-8]
        if not matched:
            raise ValueError(f"Missing raw-data entry for scale={scale} in source config.")
        chosen.append(matched[0])
    return chosen


def _time_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("time_scale_exponent", 1.0))


def _field_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("field_scale_exponent", 0.0))


def _force_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("force_scale_exponent", 0.0))


def _common_raw_indices_from_source_cfg(entries: list[dict[str, Any]], cfg: dict[str, Any]) -> np.ndarray:
    raw_cfg = dict(cfg["raw_data"])
    dataset_cfg = dict(cfg["dataset"])
    total_per_scale = int(raw_cfg["train_size_per_scale"]) + int(raw_cfg["test_size_per_scale"])
    rng = np.random.default_rng(int(dataset_cfg.get("split_seed", 2026)))

    counts = []
    for entry in entries:
        path = resolve_project_path(entry["path"])
        with h5py.File(path, "r") as h5_file:
            counts.append(int(h5_file[str(raw_cfg.get("u_key", "u"))].shape[0]))
    max_available = min(counts)
    if total_per_scale > max_available:
        raise ValueError(
            f"Requested {total_per_scale} samples per scale, but only {max_available} aligned trajectories are available."
        )
    return np.sort(rng.choice(max_available, size=total_per_scale, replace=False).astype(np.int64))


def _build_ns_contextual_grid(height: int, width: int) -> np.ndarray:
    y = np.linspace(0.0, 1.0, num=height, endpoint=False, dtype=np.float32)
    x = np.linspace(0.0, 1.0, num=width, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.stack([yy, xx], axis=-1).astype(np.float32)


def _build_ns_contextual_windows_from_raw(
    source_cfg: dict[str, Any],
    *,
    split_name: str,
    horizons: list[int],
    anchor_stride: int,
) -> dict[str, np.ndarray]:
    entries = _select_raw_entries(source_cfg, [float(source_cfg["scaling_rule"]["base_scale"])])
    if len(entries) != 1:
        raise ValueError("Direct ns_contextual window export currently expects a single raw scale.")
    entry = entries[0]
    raw_cfg = dict(source_cfg["raw_data"])
    task_cfg = dict(source_cfg.get("task", {}))
    target_field_channels = int(task_cfg.get("target_field_channels", 0))
    train_size_per_scale = int(raw_cfg["train_size_per_scale"])
    test_size_per_scale = int(raw_cfg["test_size_per_scale"])
    total_per_scale = train_size_per_scale + test_size_per_scale
    raw_indices = _common_raw_indices_from_source_cfg(entries, source_cfg)
    if split_name == "train":
        local_positions = np.arange(train_size_per_scale, dtype=np.int64)
    elif split_name == "test":
        local_positions = np.arange(train_size_per_scale, total_per_scale, dtype=np.int64)
    else:
        raise ValueError(f"Unsupported split: {split_name}")
    chosen_raw = raw_indices[local_positions]

    dt = float(raw_cfg.get("dt", 0.1))
    time_stride = int(raw_cfg.get("time_stride", 1))
    space_stride = int(raw_cfg.get("space_stride", 1))
    scale = float(entry.get("scale", 1.0))
    u_key = str(raw_cfg.get("u_key", "u"))
    f_key = str(raw_cfg.get("f_key", "f"))
    mu_key = str(raw_cfg.get("mu_key", "mu"))
    max_h = max(horizons)
    num_selected = int(chosen_raw.shape[0])

    with h5py.File(resolve_project_path(entry["path"]), "r") as h5_file:
        full_time_len = int(h5_file[u_key].shape[-1])
        time_len = len(range(0, full_time_len, time_stride))
        height = int(len(range(0, int(h5_file[u_key].shape[1]), space_stride)))
        width = int(len(range(0, int(h5_file[u_key].shape[2]), space_stride)))
        windows_per_traj = len(range(0, time_len - max_h, anchor_stride))
        total_windows = num_selected * windows_per_traj

        y_tail_shape = (len(horizons), height, width, target_field_channels or 1)
        payload: dict[str, np.ndarray] = {
            "x": np.empty((total_windows, height, width, 2), dtype=np.float32),
            "y": np.empty((total_windows, *y_tail_shape), dtype=np.float32),
            "delta_t": np.empty((total_windows, len(horizons)), dtype=np.float32),
            "anchor_t": np.empty((total_windows, 1), dtype=np.float32),
            "target_t": np.empty((total_windows, len(horizons)), dtype=np.float32),
            "consts": np.full((total_windows, 1), scale, dtype=np.float32),
            "params": np.empty((total_windows, 1), dtype=np.float32),
            "indices": np.arange(total_windows, dtype=np.int64),
            "source_scale_index": np.zeros(total_windows, dtype=np.int64),
            "traj_index": np.empty(total_windows, dtype=np.int64),
            "anchor_index": np.empty(total_windows, dtype=np.int64),
            "local_index": np.empty(total_windows, dtype=np.int64),
        }

        base_times = np.arange(time_len, dtype=np.float32) * np.float32(dt * time_stride * _time_factor(scale, source_cfg))
        field_factor = np.float32(_field_factor(scale, source_cfg))
        force_factor = np.float32(_force_factor(scale, source_cfg))
        write_index = 0

        for traj_index, raw_index in enumerate(chosen_raw.tolist()):
            raw_u = h5_file[u_key][raw_index, ::space_stride, ::space_stride, ::time_stride].astype(np.float32)
            raw_f = h5_file[f_key][raw_index, ::space_stride, ::space_stride].astype(np.float32)
            raw_mu = np.float32(h5_file[mu_key][raw_index])

            u = np.moveaxis(raw_u, -1, 0) * field_factor
            f = raw_f * force_factor
            f_stack = np.repeat(f[None, ...], u.shape[0], axis=0)
            x_full = np.stack([u, f_stack], axis=-1)

            for anchor in range(0, u.shape[0] - max_h, anchor_stride):
                target_ids = [anchor + horizon for horizon in horizons]
                target = u[target_ids][..., None]
                if target_field_channels > 0:
                    target = target[..., :target_field_channels]
                payload["x"][write_index] = x_full[anchor]
                payload["y"][write_index] = target.astype(np.float32)
                payload["delta_t"][write_index] = base_times[target_ids] - base_times[anchor]
                payload["anchor_t"][write_index, 0] = base_times[anchor]
                payload["target_t"][write_index] = base_times[target_ids]
                payload["params"][write_index, 0] = raw_mu * np.float32(scale ** float(source_cfg["scaling_rule"]["parameter_scale"]["mu"]))
                payload["traj_index"][write_index] = traj_index
                payload["anchor_index"][write_index] = anchor
                payload["local_index"][write_index] = int(local_positions[traj_index])
                write_index += 1

    if write_index != total_windows:
        raise RuntimeError(f"Expected {total_windows} windows but wrote {write_index} for ns_contextual {split_name}.")
    return payload


def build_windows(
    split_path: Path,
    horizons: list[int],
    anchor_stride: int,
    samples_per_scale: int | None,
) -> dict[str, np.ndarray]:
    raw = np.load(split_path)
    u = raw["u"].astype(np.float32)
    u0 = raw["u0"].astype(np.float32)
    consts = raw["consts"].astype(np.float32)
    params = raw["params"].astype(np.float32)
    x_coordinate = raw["x_coordinate"].astype(np.float32)
    t_coordinate = raw["t_coordinate"].astype(np.float32)
    source_indices = raw["source_indices"].astype(np.int64) if "source_indices" in raw.files else raw["indices"].astype(np.int64)
    source_scale_index = raw["source_scale_index"].astype(np.int64) if "source_scale_index" in raw.files else raw["scale_index"].astype(np.int64)
    task_cfg = load_yaml(split_path.parent / "task_config.yaml")
    target_field_channels = int(dict(task_cfg.get("task", {})).get("target_field_channels", 0))

    max_h = max(horizons)
    total_windows = 0
    for sample_idx in range(u.shape[0]):
        full_u = np.concatenate([u0[sample_idx : sample_idx + 1], u[sample_idx]], axis=0).astype(np.float32)
        times = t_coordinate[sample_idx].astype(np.float32)
        if full_u.shape[0] != times.shape[0]:
            raise ValueError(f"Trajectory/time mismatch in {split_path}: {full_u.shape[0]} vs {times.shape[0]}")
        total_windows += len(range(0, full_u.shape[0] - max_h, anchor_stride))

    y_tail_shape = (len(horizons), *u.shape[2:])
    if target_field_channels > 0 and u.ndim >= 5:
        y_tail_shape = (len(horizons), *u.shape[2:-1], target_field_channels)

    payload: dict[str, np.ndarray] = {
        "x": np.empty((total_windows, *u0.shape[1:]), dtype=np.float32),
        "y": np.empty((total_windows, *y_tail_shape), dtype=np.float32),
        "delta_t": np.empty((total_windows, len(horizons)), dtype=np.float32),
        "anchor_t": np.empty((total_windows, 1), dtype=np.float32),
        "target_t": np.empty((total_windows, len(horizons)), dtype=np.float32),
        "consts": np.empty((total_windows, *consts.shape[1:]), dtype=np.float32),
        "params": np.empty((total_windows, *params.shape[1:]), dtype=np.float32),
        "indices": np.arange(total_windows, dtype=np.int64),
        "source_scale_index": np.empty(total_windows, dtype=np.int64),
        "traj_index": np.empty(total_windows, dtype=np.int64),
        "anchor_index": np.empty(total_windows, dtype=np.int64),
        "local_index": np.empty(total_windows, dtype=np.int64),
    }

    write_index = 0
    for sample_idx in range(u.shape[0]):
        full_u = np.concatenate([u0[sample_idx : sample_idx + 1], u[sample_idx]], axis=0).astype(np.float32)
        times = t_coordinate[sample_idx].astype(np.float32)

        for anchor in range(0, full_u.shape[0] - max_h, anchor_stride):
            target_ids = [anchor + horizon for horizon in horizons]
            target = full_u[target_ids]
            if target_field_channels > 0 and target.ndim >= 4:
                target = target[..., :target_field_channels]
            payload["x"][write_index] = full_u[anchor]
            payload["y"][write_index] = target
            payload["delta_t"][write_index] = times[target_ids] - times[anchor]
            payload["anchor_t"][write_index, 0] = times[anchor]
            payload["target_t"][write_index] = times[target_ids]
            payload["consts"][write_index] = consts[sample_idx]
            payload["params"][write_index] = params[sample_idx]
            payload["source_scale_index"][write_index] = source_scale_index[sample_idx]
            payload["traj_index"][write_index] = sample_idx
            payload["anchor_index"][write_index] = anchor
            local_index = int(source_indices[sample_idx])
            if samples_per_scale is not None and samples_per_scale > 0:
                local_index = local_index % int(samples_per_scale)
            payload["local_index"][write_index] = local_index
            write_index += 1

    if write_index != total_windows:
        raise RuntimeError(f"Expected {total_windows} windows but wrote {write_index} for {split_path}.")
    return payload


def export_dataset(source_root: Path, output_root: Path, horizons: list[int], anchor_stride: int) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    task_config = load_yaml(source_root / "task_config.yaml")
    samples_per_scale = None
    if task_config:
        samples_per_scale = int(task_config["dataset"].get("samples_per_scale", 0)) or None

    train_payload = build_windows(source_root / "train.npz", horizons, anchor_stride, samples_per_scale)
    test_payload = build_windows(source_root / "test.npz", horizons, anchor_stride, samples_per_scale)
    np.savez_compressed(output_root / "train.npz", **train_payload)
    np.savez_compressed(output_root / "test.npz", **test_payload)

    metadata = load_yaml(source_root / "metadata.yaml")
    metadata["dimtime"] = {
        "horizons": [int(x) for x in horizons],
        "anchor_stride": int(anchor_stride),
        "train_windows": int(train_payload["x"].shape[0]),
        "test_windows": int(test_payload["x"].shape[0]),
    }
    metadata["source_dataset_root"] = str(source_root)
    write_yaml(output_root / "metadata.yaml", metadata)

    if task_config:
        task_config["dataset"]["output_root"] = str(output_root)
        write_yaml(output_root / "task_config.yaml", task_config)


def export_ns_contextual_dataset_from_config(
    config_path: Path,
    output_root: Path,
    horizons: list[int],
    anchor_stride: int,
) -> None:
    source_cfg = load_yaml(config_path)
    output_root.mkdir(parents=True, exist_ok=True)

    train_payload = _build_ns_contextual_windows_from_raw(
        source_cfg,
        split_name="train",
        horizons=horizons,
        anchor_stride=anchor_stride,
    )
    test_payload = _build_ns_contextual_windows_from_raw(
        source_cfg,
        split_name="test",
        horizons=horizons,
        anchor_stride=anchor_stride,
    )
    _save_split_directory(output_root / "train", train_payload)
    _save_split_directory(output_root / "test", test_payload)

    raw_cfg = dict(source_cfg["raw_data"])
    dataset_cfg = dict(source_cfg["dataset"])
    scale_values = [float(x) for x in dataset_cfg["scale_values"]]
    metadata = {
        "task_name": source_cfg["task"]["name"],
        "family": source_cfg["task"]["family"],
        "similarity_mode": "physical_view_from_reference",
        "coordinate_representation": source_cfg["scaling_rule"]["coordinate_representation"],
        "scale_values": scale_values,
        "samples_per_scale": int(dataset_cfg["samples_per_scale"]),
        "train_size": int(dataset_cfg["train_size"]),
        "test_size": int(dataset_cfg["test_size"]),
        "total_size": int(dataset_cfg["total_size"]),
        "selected_scale": scale_values[0] if len(scale_values) == 1 else None,
        "raw_data_kind": raw_cfg["kind"],
        "raw_sources": [
            {
                "scale": float(entry["scale"]),
                "path": str(resolve_project_path(entry["path"])),
                "params": dict(entry.get("params", {})),
            }
            for entry in _select_raw_entries(source_cfg, [float(source_cfg["scaling_rule"]["base_scale"])])
        ],
        "dimtime": {
            "horizons": [int(x) for x in horizons],
            "anchor_stride": int(anchor_stride),
            "train_windows": int(train_payload["x"].shape[0]),
            "test_windows": int(test_payload["x"].shape[0]),
        },
        "source_dataset_root": None,
        "storage_format": "npy_directory",
    }
    write_yaml(output_root / "metadata.yaml", metadata)

    task_cfg = dict(source_cfg)
    task_cfg["dataset"] = dict(task_cfg["dataset"])
    task_cfg["dataset"]["output_root"] = str(output_root)
    write_yaml(output_root / "task_config.yaml", task_cfg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", required=True)
    parser.add_argument("--anchor-stride", type=int, default=1)
    args = parser.parse_args()

    horizons = sorted({int(x) for x in args.horizons})
    if not horizons or min(horizons) <= 0:
        raise ValueError("Horizons must be positive integers.")

    export_dataset(
        source_root=resolve_project_path(args.source_root),
        output_root=resolve_project_path(args.output_root),
        horizons=horizons,
        anchor_stride=int(args.anchor_stride),
    )


if __name__ == "__main__":
    main()
