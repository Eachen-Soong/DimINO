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


DEFAULT_PARAM_KEYS = {
    "advection": ["beta"],
    "burgers": ["epsilon"],
    "reaction_diffusion": ["nu", "rho"],
    "diffusion_reaction_2d": ["Du", "Dv"],
    "ns_contextual": ["mu"],
    "torus_vis_force": ["mu"],
}


def _task_family(cfg: dict[str, Any]) -> str:
    return str(cfg["task"]["family"])


def _param_keys(cfg: dict[str, Any]) -> list[str]:
    task = dict(cfg.get("task", {}))
    if "param_keys" in task:
        return [str(x) for x in task["param_keys"]]
    scaling_rule = dict(cfg.get("scaling_rule", {}))
    if scaling_rule.get("parameter_scale"):
        return [str(x) for x in scaling_rule["parameter_scale"].keys()]
    return list(DEFAULT_PARAM_KEYS.get(_task_family(cfg), []))


def _requested_scales(cfg: dict[str, Any], selected_scales: list[float] | None) -> list[float]:
    if selected_scales:
        return [float(x) for x in selected_scales]
    return [float(x) for x in cfg["dataset"]["scale_values"]]


def _field_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("field_scale_exponent", 0.0))


def _time_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("time_scale_exponent", 1.0))


def _geometry_factor(scale: float, cfg: dict[str, Any]) -> float:
    return float(scale) ** float(cfg["scaling_rule"].get("geometry_scale_exponent", 0.0))


def _select_raw_entries(cfg: dict[str, Any], selected_scales: list[float] | None) -> list[dict[str, Any]]:
    wanted = _requested_scales(cfg, selected_scales)
    entries = [dict(x) for x in cfg["raw_data"]["files"]]
    chosen: list[dict[str, Any]] = []
    for scale in wanted:
        matched = [entry for entry in entries if abs(float(entry["scale"]) - float(scale)) < 1.0e-8]
        if not matched:
            raise ValueError(f"Missing raw-data entry for scale={scale} in {_task_family(cfg)} config.")
        chosen.append(matched[0])
    return chosen


def _repeat(arr: np.ndarray, repeats: int) -> np.ndarray:
    return np.repeat(arr[None, ...], repeats, axis=0)


def _build_grid_2d(height: int, width: int, scale: float, geometry_factor: float) -> np.ndarray:
    y = np.linspace(0.0, 1.0, num=height, endpoint=False, dtype=np.float32) * np.float32(geometry_factor)
    x = np.linspace(0.0, 1.0, num=width, endpoint=False, dtype=np.float32) * np.float32(geometry_factor)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    del scale
    return np.stack([yy, xx], axis=-1).astype(np.float32)


def _build_grid_from_xy(x: np.ndarray, y: np.ndarray, geometry_factor: float) -> np.ndarray:
    yy, xx = np.meshgrid(y.astype(np.float32), x.astype(np.float32), indexing="ij")
    return np.stack([yy, xx], axis=-1).astype(np.float32) * np.float32(geometry_factor)


def _load_pdebench_1d_entry(
    cfg: dict[str, Any],
    entry: dict[str, Any],
    *,
    selected_raw_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    raw_cfg = dict(cfg["raw_data"])
    path = resolve_project_path(entry["path"])
    tensor_key = str(raw_cfg.get("tensor_key", "tensor"))
    t_key = str(raw_cfg.get("t_key", "t-coordinate"))
    x_key = str(raw_cfg.get("x_key", "x-coordinate"))
    time_stride = int(raw_cfg.get("time_stride", 1))
    space_stride = int(raw_cfg.get("space_stride", 1))

    with h5py.File(path, "r") as h5_file:
        if selected_raw_indices is None:
            raw_u = h5_file[tensor_key][...].astype(np.float32)
        else:
            raw_u = h5_file[tensor_key][selected_raw_indices, ...].astype(np.float32)
        raw_t = h5_file[t_key][...].astype(np.float32)
        raw_x = h5_file[x_key][...].astype(np.float32)

    scale = float(entry["scale"])
    raw_u = raw_u[:, ::time_stride, ::space_stride]
    raw_t = raw_t[::time_stride] * np.float32(_time_factor(scale, cfg))
    raw_x = raw_x[::space_stride] * np.float32(_geometry_factor(scale, cfg))
    raw_u = raw_u * np.float32(_field_factor(scale, cfg))

    param_keys = _param_keys(cfg)
    param_values = np.array([float(entry["params"][key]) for key in param_keys], dtype=np.float32)
    return raw_u, raw_x, raw_t, param_values, scale


def _load_pdebench_2d_diff_reaction_file(
    cfg: dict[str, Any],
    entry: dict[str, Any],
    *,
    selected_raw_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_cfg = dict(cfg["raw_data"])
    path = resolve_project_path(entry["path"])
    data_key = str(raw_cfg.get("data_key", "data"))
    t_key = str(raw_cfg.get("t_key", "t"))
    x_key = str(raw_cfg.get("x_key", "x"))
    y_key = str(raw_cfg.get("y_key", "y"))
    time_stride = int(raw_cfg.get("time_stride", 1))
    space_stride = int(raw_cfg.get("space_stride", 1))
    geometry_factor = float(raw_cfg.get("geometry_factor", 1.0))

    with h5py.File(path, "r") as h5_file:
        if selected_raw_indices is None:
            raw_u = h5_file[data_key][...].astype(np.float32)
        else:
            raw_u = h5_file[data_key][selected_raw_indices, ...].astype(np.float32)
        raw_t = h5_file[t_key][...].astype(np.float32)
        raw_x = h5_file[x_key][...].astype(np.float32)
        raw_y = h5_file[y_key][...].astype(np.float32)

    scale = float(entry.get("scale", 1.0))
    raw_u = raw_u[:, ::time_stride, ::space_stride, ::space_stride, :]
    raw_u = raw_u * np.float32(_field_factor(scale, cfg))
    raw_t = raw_t[::time_stride] * np.float32(_time_factor(scale, cfg))
    raw_x = raw_x[::space_stride] * np.float32(_geometry_factor(scale, cfg))
    raw_y = raw_y[::space_stride] * np.float32(_geometry_factor(scale, cfg))
    grid = _build_grid_from_xy(raw_x, raw_y, geometry_factor)
    param_keys = _param_keys(cfg)
    param_values = np.array([float(entry["params"][key]) for key in param_keys], dtype=np.float32)
    return raw_u, grid, raw_t.astype(np.float32), param_values.astype(np.float32)


def _load_ns_contextual_entry(
    cfg: dict[str, Any],
    entry: dict[str, Any],
    *,
    selected_raw_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    raw_cfg = dict(cfg["raw_data"])
    path = resolve_project_path(entry["path"])
    u_key = str(raw_cfg.get("u_key", "u"))
    f_key = str(raw_cfg.get("f_key", "f"))
    mu_key = str(raw_cfg.get("mu_key", "mu"))
    dt = float(raw_cfg.get("dt", 0.1))
    time_stride = int(raw_cfg.get("time_stride", 1))
    space_stride = int(raw_cfg.get("space_stride", 1))

    with h5py.File(path, "r") as h5_file:
        if selected_raw_indices is None:
            raw_u = h5_file[u_key][...].astype(np.float32)
            raw_f = h5_file[f_key][...].astype(np.float32)
            raw_mu = h5_file[mu_key][...].astype(np.float32)
        else:
            raw_u = h5_file[u_key][selected_raw_indices, ...].astype(np.float32)
            raw_f = h5_file[f_key][selected_raw_indices, ...].astype(np.float32)
            raw_mu = h5_file[mu_key][selected_raw_indices, ...].astype(np.float32)

    # Raw layout is [B, H, W, T]. Convert to [B, T, H, W].
    raw_u = np.moveaxis(raw_u, -1, 1)
    raw_u = raw_u[:, ::time_stride, ::space_stride, ::space_stride]
    if raw_f.ndim == 3:
        raw_f = raw_f[:, ::space_stride, ::space_stride]
    elif raw_f.ndim == 4:
        raw_f = np.moveaxis(raw_f, -1, 1)
        raw_f = raw_f[:, ::time_stride, ::space_stride, ::space_stride]
    else:
        raise ValueError(f"Unsupported forcing tensor rank for ns_contextual: {raw_f.shape}")
    num_steps = raw_u.shape[1]
    times = np.arange(num_steps, dtype=np.float32) * np.float32(dt * time_stride)

    scale = float(entry.get("scale", 1.0))
    field_factor = np.float32(_field_factor(scale, cfg))
    force_factor = np.float32(scale ** float(cfg["scaling_rule"].get("force_scale_exponent", 0.0)))
    raw_u = raw_u * field_factor
    raw_f = raw_f * force_factor
    times = times * np.float32(_time_factor(scale, cfg))
    grid = _build_grid_2d(raw_u.shape[2], raw_u.shape[3], scale, _geometry_factor(scale, cfg))

    param_keys = _param_keys(cfg)
    if param_keys != ["mu"]:
        raise ValueError(f"ns_contextual currently expects param_keys=['mu'], got {param_keys}.")
    if raw_f.ndim == 3:
        raw_f = np.repeat(raw_f[:, None, ...], raw_u.shape[1], axis=1)
    if raw_f.shape != raw_u.shape:
        raise ValueError(f"ns_contextual forcing/field mismatch: u={raw_u.shape}, f={raw_f.shape}")
    raw_u = np.stack([raw_u, raw_f], axis=-1)
    param_values = raw_mu.reshape(-1, 1).astype(np.float32)
    return raw_u, grid, times, param_values, scale


def _load_entry(
    cfg: dict[str, Any],
    entry: dict[str, Any],
    *,
    selected_raw_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    raw_kind = str(cfg["raw_data"]["kind"])
    if raw_kind == "pdebench_1d":
        return _load_pdebench_1d_entry(cfg, entry, selected_raw_indices=selected_raw_indices)
    if raw_kind == "pdebench_2d_diff_reaction":
        raw_u, grid, raw_t, param_values = _load_pdebench_2d_diff_reaction_file(
            cfg,
            entry,
            selected_raw_indices=selected_raw_indices,
        )
        return raw_u, grid, raw_t, param_values, float(entry.get("scale", 1.0))
    if raw_kind == "fourierflow_ns_contextual":
        return _load_ns_contextual_entry(cfg, entry, selected_raw_indices=selected_raw_indices)
    raise ValueError(f"Unsupported raw_data.kind: {raw_kind}")


def _make_payload_dict() -> dict[str, list[np.ndarray]]:
    return {
        "u": [],
        "u0": [],
        "consts": [],
        "params": [],
        "x_coordinate": [],
        "t_coordinate": [],
        "scale_index": [],
        "indices": [],
        "source_scale_index": [],
        "source_indices": [],
        "raw_source_indices": [],
    }


def _finalize_payload(payload: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate(values, axis=0) for key, values in payload.items()}


def _available_trajectory_count(cfg: dict[str, Any], entry: dict[str, Any]) -> int:
    raw_cfg = dict(cfg["raw_data"])
    raw_kind = str(raw_cfg["kind"])
    path = resolve_project_path(entry["path"])
    if raw_kind == "pdebench_1d":
        key = str(raw_cfg.get("tensor_key", "tensor"))
    elif raw_kind == "pdebench_2d_diff_reaction":
        key = str(raw_cfg.get("data_key", "data"))
    elif raw_kind == "fourierflow_ns_contextual":
        key = str(raw_cfg.get("u_key", "u"))
    else:
        raise ValueError(f"Unsupported raw_data.kind: {raw_kind}")

    with h5py.File(path, "r") as h5_file:
        return int(h5_file[key].shape[0])


def _common_raw_indices(entries: list[dict[str, Any]], cfg: dict[str, Any]) -> np.ndarray:
    raw_cfg = dict(cfg["raw_data"])
    dataset_cfg = dict(cfg["dataset"])
    total_per_scale = int(raw_cfg["train_size_per_scale"]) + int(raw_cfg["test_size_per_scale"])
    rng = np.random.default_rng(int(dataset_cfg.get("split_seed", 2026)))

    counts = []
    for entry in entries:
        counts.append(_available_trajectory_count(cfg, entry))
    max_available = min(counts)
    if total_per_scale > max_available:
        raise ValueError(
            f"Requested {total_per_scale} samples per scale for {_task_family(cfg)}, "
            f"but only {max_available} aligned trajectories are available."
        )
    return np.sort(rng.choice(max_available, size=total_per_scale, replace=False).astype(np.int64))


def _build_split_payload(
    cfg: dict[str, Any],
    entries: list[dict[str, Any]],
    *,
    raw_indices: np.ndarray,
    local_positions: np.ndarray,
) -> dict[str, np.ndarray]:
    payload = _make_payload_dict()

    running_index = 0
    for scale_index, entry in enumerate(entries):
        chosen_raw = raw_indices[local_positions]
        local_ids = local_positions.astype(np.int64)
        tensor, x_coord, t_coord, param_values, scale = _load_entry(
            cfg,
            entry,
            selected_raw_indices=chosen_raw,
        )

        u = tensor
        u0 = u[:, 0].astype(np.float32)
        u_rest = u[:, 1:].astype(np.float32)
        batch_size = u.shape[0]
        if param_values.ndim == 1:
            params = _repeat(param_values.astype(np.float32), batch_size)
        elif param_values.ndim == 2 and param_values.shape[0] == batch_size:
            params = param_values.astype(np.float32)
        else:
            raise ValueError(
                f"Unsupported parameter array shape {param_values.shape} for scale={scale} in {_task_family(cfg)}."
            )

        payload["u"].append(u_rest)
        payload["u0"].append(u0)
        payload["consts"].append(np.full((batch_size, 1), scale, dtype=np.float32))
        payload["params"].append(params)
        payload["x_coordinate"].append(_repeat(x_coord.astype(np.float32), batch_size))
        payload["t_coordinate"].append(_repeat(t_coord.astype(np.float32), batch_size))
        payload["scale_index"].append(np.full(batch_size, scale_index, dtype=np.int64))
        payload["indices"].append(np.arange(running_index, running_index + batch_size, dtype=np.int64))
        payload["source_scale_index"].append(np.full(batch_size, scale_index, dtype=np.int64))
        payload["source_indices"].append(local_ids)
        payload["raw_source_indices"].append(chosen_raw.astype(np.int64))
        running_index += batch_size

    return _finalize_payload(payload)


def _build_pdebench_2d_diff_reaction_split(
    cfg: dict[str, Any],
    *,
    local_positions: np.ndarray,
) -> dict[str, np.ndarray]:
    raw_cfg = dict(cfg["raw_data"])
    dataset_cfg = dict(cfg["dataset"])
    train_size_per_file = int(raw_cfg["train_size_per_file"])
    test_size_per_file = int(raw_cfg["test_size_per_file"])
    total_per_file = train_size_per_file + test_size_per_file
    rng = np.random.default_rng(int(dataset_cfg.get("split_seed", 2026)))
    payload = _make_payload_dict()
    running_index = 0
    running_source_index = 0

    for entry in [dict(x) for x in raw_cfg["files"]]:
        tensor, x_coord, t_coord, param_values = _load_pdebench_2d_diff_reaction_file(cfg, entry)
        if total_per_file > int(tensor.shape[0]):
            raise ValueError(
                f"Requested {total_per_file} samples from {entry['path']}, "
                f"but only {tensor.shape[0]} are available."
            )
        chosen_raw = np.sort(rng.choice(int(tensor.shape[0]), size=total_per_file, replace=False).astype(np.int64))
        picked = chosen_raw[local_positions]
        local_ids = running_source_index + local_positions.astype(np.int64)

        u = tensor[picked]
        u0 = u[:, 0].astype(np.float32)
        u_rest = u[:, 1:].astype(np.float32)
        batch_size = u.shape[0]

        payload["u"].append(u_rest)
        payload["u0"].append(u0)
        payload["consts"].append(np.ones((batch_size, 1), dtype=np.float32))
        payload["params"].append(_repeat(param_values.astype(np.float32), batch_size))
        payload["x_coordinate"].append(_repeat(x_coord.astype(np.float32), batch_size))
        payload["t_coordinate"].append(_repeat(t_coord.astype(np.float32), batch_size))
        payload["scale_index"].append(np.zeros(batch_size, dtype=np.int64))
        payload["indices"].append(np.arange(running_index, running_index + batch_size, dtype=np.int64))
        payload["source_scale_index"].append(np.zeros(batch_size, dtype=np.int64))
        payload["source_indices"].append(local_ids)
        payload["raw_source_indices"].append(picked.astype(np.int64))
        running_index += batch_size
        running_source_index += total_per_file

    return _finalize_payload(payload)


def _export_pdebench_2d_diff_reaction_collection(
    cfg: dict[str, Any],
    output_root: Path,
) -> None:
    raw_cfg = dict(cfg["raw_data"])
    train_size_per_file = int(raw_cfg["train_size_per_file"])
    test_size_per_file = int(raw_cfg["test_size_per_file"])

    output_root.mkdir(parents=True, exist_ok=True)
    train_payload = _build_pdebench_2d_diff_reaction_split(
        cfg,
        local_positions=np.arange(train_size_per_file, dtype=np.int64),
    )
    test_payload = _build_pdebench_2d_diff_reaction_split(
        cfg,
        local_positions=np.arange(train_size_per_file, train_size_per_file + test_size_per_file, dtype=np.int64),
    )
    np.savez_compressed(output_root / "train.npz", **train_payload)
    np.savez_compressed(output_root / "test.npz", **test_payload)

    num_files = len(raw_cfg["files"])
    total_per_file = train_size_per_file + test_size_per_file
    task_cfg = dict(cfg)
    task_cfg["dataset"] = dict(task_cfg["dataset"])
    task_cfg["dataset"]["output_root"] = str(output_root)
    task_cfg["dataset"]["scale_values"] = [1.0]
    task_cfg["dataset"]["samples_per_scale"] = int(num_files * total_per_file)
    task_cfg["dataset"]["train_size"] = int(num_files * train_size_per_file)
    task_cfg["dataset"]["test_size"] = int(num_files * test_size_per_file)
    task_cfg["dataset"]["total_size"] = int(num_files * total_per_file)
    task_cfg["task"] = dict(task_cfg["task"])
    task_cfg["task"]["param_keys"] = _param_keys(cfg)
    write_yaml(output_root / "task_config.yaml", task_cfg)

    metadata = {
        "task_name": task_cfg["task"]["name"],
        "family": task_cfg["task"]["family"],
        "similarity_mode": "no_scale_grouping",
        "coordinate_representation": task_cfg["scaling_rule"]["coordinate_representation"],
        "scale_values": [1.0],
        "samples_per_scale": int(num_files * total_per_file),
        "train_size": int(num_files * train_size_per_file),
        "test_size": int(num_files * test_size_per_file),
        "total_size": int(num_files * total_per_file),
        "selected_scale": 1.0,
        "raw_data_kind": raw_cfg["kind"],
        "raw_sources": [
            {
                "path": str(resolve_project_path(entry["path"])),
                "params": dict(entry["params"]),
            }
            for entry in raw_cfg["files"]
        ],
    }
    write_yaml(output_root / "metadata.yaml", metadata)


def export_dataset(
    config_path: Path,
    output_root: Path,
    *,
    selected_scales: list[float] | None = None,
) -> None:
    cfg = load_yaml(config_path)
    raw_kind = str(cfg["raw_data"]["kind"])
    if raw_kind == "pdebench_2d_diff_reaction_collection":
        _export_pdebench_2d_diff_reaction_collection(cfg, output_root)
        return

    entries = _select_raw_entries(cfg, selected_scales)
    raw_cfg = dict(cfg["raw_data"])
    train_size_per_scale = int(raw_cfg["train_size_per_scale"])
    test_size_per_scale = int(raw_cfg["test_size_per_scale"])
    total_per_scale = train_size_per_scale + test_size_per_scale
    raw_indices = _common_raw_indices(entries, cfg)
    train_positions = np.arange(train_size_per_scale, dtype=np.int64)
    test_positions = np.arange(train_size_per_scale, total_per_scale, dtype=np.int64)

    output_root.mkdir(parents=True, exist_ok=True)
    train_payload = _build_split_payload(cfg, entries, raw_indices=raw_indices, local_positions=train_positions)
    test_payload = _build_split_payload(cfg, entries, raw_indices=raw_indices, local_positions=test_positions)
    np.savez_compressed(output_root / "train.npz", **train_payload)
    np.savez_compressed(output_root / "test.npz", **test_payload)

    scale_values = [float(entry["scale"]) for entry in entries]
    task_cfg = dict(cfg)
    task_cfg["dataset"] = dict(task_cfg["dataset"])
    task_cfg["dataset"]["output_root"] = str(output_root)
    task_cfg["dataset"]["scale_values"] = scale_values
    task_cfg["dataset"]["samples_per_scale"] = int(total_per_scale)
    task_cfg["dataset"]["train_size"] = int(train_size_per_scale * len(scale_values))
    task_cfg["dataset"]["test_size"] = int(test_size_per_scale * len(scale_values))
    task_cfg["dataset"]["total_size"] = int(total_per_scale * len(scale_values))
    task_cfg["task"] = dict(task_cfg["task"])
    task_cfg["task"]["param_keys"] = _param_keys(cfg)
    write_yaml(output_root / "task_config.yaml", task_cfg)

    metadata = {
        "task_name": task_cfg["task"]["name"],
        "family": task_cfg["task"]["family"],
        "similarity_mode": "physical_view_from_reference",
        "coordinate_representation": task_cfg["scaling_rule"]["coordinate_representation"],
        "scale_values": scale_values,
        "samples_per_scale": int(total_per_scale),
        "train_size": int(train_size_per_scale * len(scale_values)),
        "test_size": int(test_size_per_scale * len(scale_values)),
        "total_size": int(total_per_scale * len(scale_values)),
        "selected_scale": scale_values[0] if len(scale_values) == 1 else None,
        "raw_data_kind": raw_cfg["kind"],
        "raw_sources": [
            {
                "scale": float(entry["scale"]),
                "path": str(resolve_project_path(entry["path"])),
                "params": dict(entry.get("params", {})),
            }
            for entry in entries
        ],
    }
    write_yaml(output_root / "metadata.yaml", metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scale-values", type=float, nargs="*")
    args = parser.parse_args()

    export_dataset(
        config_path=resolve_project_path(args.config),
        output_root=resolve_project_path(args.output_root),
        selected_scales=[float(x) for x in args.scale_values] if args.scale_values else None,
    )


if __name__ == "__main__":
    main()
