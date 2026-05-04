from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, load_yaml, resolve_project_path, write_yaml

ensure_project_imports()


PARAM_KEYS = {
    "advection": ["beta"],
    "burgers": ["epsilon"],
    "reaction_diffusion": ["nu", "rho"],
    "diffusion_reaction_2d": ["Du", "Dv"],
    "ns_contextual": ["mu"],
    "torus_vis_force": ["mu"],
}


def infer_param_keys(task_config: dict) -> list[str]:
    task = dict(task_config.get("task", {}))
    if "param_keys" in task:
        return [str(x) for x in task["param_keys"]]
    scaling_rule = dict(task_config.get("scaling_rule", {}))
    if scaling_rule.get("parameter_scale"):
        return [str(x) for x in scaling_rule["parameter_scale"].keys()]
    family = str(task.get("family", ""))
    return list(PARAM_KEYS.get(family, []))


def scale_params(
    params: np.ndarray,
    *,
    param_keys: list[str],
    parameter_scale: dict[str, float],
    scale: float,
) -> np.ndarray:
    out = params.astype(np.float32).copy()
    for idx, key in enumerate(param_keys):
        exponent = float(parameter_scale.get(key, 0.0))
        out[..., idx] = out[..., idx] * np.float32(float(scale) ** exponent)
    return out


def infer_input_channel_scale_exponents(task_config: dict) -> list[float]:
    scaling_rule = dict(task_config.get("scaling_rule", {}))
    values = scaling_rule.get("input_channel_scale_exponents", [])
    return [float(x) for x in values]


def scale_input_channels(
    x: np.ndarray,
    *,
    input_channel_scale_exponents: list[float],
    field_scale_exponent: float,
    scale: float,
) -> np.ndarray:
    if not input_channel_scale_exponents:
        return (x * np.float32(float(scale) ** float(field_scale_exponent))).astype(np.float32)

    factor = np.power(np.float32(scale), np.asarray(input_channel_scale_exponents, dtype=np.float32))
    if x.ndim <= 2:
        if factor.shape[0] != 1:
            raise ValueError(
                f"Input sample has no explicit channel axis but got "
                f"{factor.shape[0]} input_channel_scale_exponents."
            )
        return (x * factor[0]).astype(np.float32)
    if x.shape[-1] != factor.shape[0]:
        raise ValueError(
            f"Input channel mismatch: sample has {x.shape[-1]} channels but "
            f"got {factor.shape[0]} input_channel_scale_exponents."
        )
    view = factor.reshape(*([1] * (x.ndim - 1)), -1)
    return (x * view).astype(np.float32)


def augment_split(
    source_npz: Path,
    *,
    param_keys: list[str],
    field_scale_exponent: float,
    time_scale_exponent: float,
    parameter_scale: dict[str, float],
    augment_scales: list[float],
    input_channel_scale_exponents: list[float],
) -> dict[str, np.ndarray]:
    raw = np.load(source_npz)
    x = raw["x"].astype(np.float32)
    y = raw["y"].astype(np.float32)
    delta_t = raw["delta_t"].astype(np.float32)
    anchor_t = raw["anchor_t"].astype(np.float32)
    target_t = raw["target_t"].astype(np.float32)
    params = raw["params"].astype(np.float32)
    x_coordinate = raw["x_coordinate"].astype(np.float32)
    local_index = raw["local_index"].astype(np.int64)
    anchor_index = raw["anchor_index"].astype(np.int64)

    payload: dict[str, list[np.ndarray]] = {
        "x": [],
        "y": [],
        "delta_t": [],
        "anchor_t": [],
        "target_t": [],
        "consts": [],
        "params": [],
        "x_coordinate": [],
        "indices": [],
        "source_scale_index": [],
        "traj_index": [],
        "anchor_index": [],
        "local_index": [],
        "view_scale": [],
        "is_transformed": [],
    }

    for sample_idx in range(x.shape[0]):
        for scale in augment_scales:
            scale = float(scale)
            time_factor = np.float32(scale ** time_scale_exponent)
            field_factor = np.float32(scale ** field_scale_exponent)
            payload["x"].append(
                scale_input_channels(
                    x[sample_idx],
                    input_channel_scale_exponents=input_channel_scale_exponents,
                    field_scale_exponent=field_scale_exponent,
                    scale=scale,
                )
            )
            payload["y"].append((y[sample_idx] * field_factor).astype(np.float32))
            payload["delta_t"].append((delta_t[sample_idx] * time_factor).astype(np.float32))
            payload["anchor_t"].append((anchor_t[sample_idx] * time_factor).astype(np.float32))
            payload["target_t"].append((target_t[sample_idx] * time_factor).astype(np.float32))
            payload["consts"].append(np.array([scale], dtype=np.float32))
            payload["params"].append(
                scale_params(
                    params[sample_idx],
                    param_keys=param_keys,
                    parameter_scale=parameter_scale,
                    scale=scale,
                )
            )
            payload["x_coordinate"].append(x_coordinate[sample_idx].astype(np.float32))
            payload["indices"].append(np.array([len(payload["indices"])], dtype=np.int64))
            payload["source_scale_index"].append(np.array([0 if scale == 1.0 else -1], dtype=np.int64))
            payload["traj_index"].append(np.array([sample_idx], dtype=np.int64))
            payload["anchor_index"].append(np.array([anchor_index[sample_idx]], dtype=np.int64))
            payload["local_index"].append(np.array([local_index[sample_idx]], dtype=np.int64))
            payload["view_scale"].append(np.array([scale], dtype=np.float32))
            payload["is_transformed"].append(np.array([0 if abs(scale - 1.0) < 1.0e-8 else 1], dtype=np.int64))

    out: dict[str, np.ndarray] = {}
    squeeze_keys = {"indices", "source_scale_index", "traj_index", "anchor_index", "local_index", "is_transformed"}
    for key, values in payload.items():
        out[key] = np.stack(values, axis=0)
        if out[key].shape[-1] == 1 and key in squeeze_keys:
            out[key] = out[key].reshape(-1)
    return out


def export_dataset(source_root: Path, output_root: Path, augment_scales: list[float]) -> None:
    task_config = load_yaml(source_root / "task_config.yaml")
    scaling_rule = dict(task_config["scaling_rule"])
    param_keys = infer_param_keys(task_config)
    field_scale_exponent = float(scaling_rule.get("field_scale_exponent", 0.0))
    time_scale_exponent = float(scaling_rule.get("time_scale_exponent", 1.0))
    parameter_scale = dict(scaling_rule.get("parameter_scale", {}))
    input_channel_scale_exponents = infer_input_channel_scale_exponents(task_config)

    output_root.mkdir(parents=True, exist_ok=True)
    train_payload = augment_split(
        source_root / "train.npz",
        param_keys=param_keys,
        field_scale_exponent=field_scale_exponent,
        time_scale_exponent=time_scale_exponent,
        parameter_scale=parameter_scale,
        augment_scales=augment_scales,
        input_channel_scale_exponents=input_channel_scale_exponents,
    )
    test_payload = augment_split(
        source_root / "test.npz",
        param_keys=param_keys,
        field_scale_exponent=field_scale_exponent,
        time_scale_exponent=time_scale_exponent,
        parameter_scale=parameter_scale,
        augment_scales=augment_scales,
        input_channel_scale_exponents=input_channel_scale_exponents,
    )
    np.savez_compressed(output_root / "train.npz", **train_payload)
    np.savez_compressed(output_root / "test.npz", **test_payload)

    metadata = load_yaml(source_root / "metadata.yaml")
    metadata["dimtime_aug"] = {
        "augment_scales": [float(x) for x in augment_scales],
        "train_samples": int(train_payload["x"].shape[0]),
        "test_samples": int(test_payload["x"].shape[0]),
    }
    metadata["source_dataset_root"] = str(source_root)
    write_yaml(output_root / "metadata.yaml", metadata)
    write_yaml(output_root / "task_config.yaml", task_config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--augment-scales", type=float, nargs="+", required=True)
    args = parser.parse_args()

    export_dataset(
        source_root=resolve_project_path(args.source_root),
        output_root=resolve_project_path(args.output_root),
        augment_scales=[float(x) for x in args.augment_scales],
    )


if __name__ == "__main__":
    main()
