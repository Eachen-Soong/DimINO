from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, load_yaml, resolve_project_path, write_yaml

ensure_project_imports()

from train import (
    NPZTimeDataset,
    NPYDirectoryTimeDataset,
    OnTheFlyAugmentDataset,
    build_model_from_task,
    collate_batch,
)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    diff = (a - b).reshape(-1)
    base = b.reshape(-1)
    denom = max(float(np.linalg.norm(base)), 1.0e-12)
    return float(np.linalg.norm(diff) / denom)


def load_checkpoint_state(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    raw = torch.load(resolve_project_path(checkpoint_path), map_location=device)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        return raw
    return {"model_state_dict": raw}


def build_test_dataset(task_cfg: dict[str, Any], augment_scales: list[float]):
    dataset_cfg = dict(task_cfg["dataset"])
    test_path = resolve_project_path(dataset_cfg["root"]) / str(dataset_cfg["test_file"])
    if test_path.is_dir():
        base = NPYDirectoryTimeDataset(test_path)
    else:
        base = NPZTimeDataset(test_path)
    task_config_path = resolve_project_path(dataset_cfg["config"])
    return OnTheFlyAugmentDataset(base, augment_scales=augment_scales, task_config_path=task_config_path)


def evaluate_dimtime_intrinsic_sti(
    task_config_path: Path,
    checkpoint_path: Path,
    *,
    augment_scales: list[float],
    batch_size: int,
) -> dict[str, Any]:
    task_cfg = load_yaml(task_config_path)
    task_section = dict(task_cfg["task"])
    model_section = dict(task_section["model"])

    model_kind = str(model_section["kind"]).strip().lower()
    if model_kind != "dimtime":
        raise ValueError(f"Intrinsic STI verification requires a DimTime model, got kind={model_section['kind']}.")

    test_dataset = build_test_dataset(task_section, augment_scales)
    dataset_root = resolve_project_path(task_section["dataset"]["root"])
    train_path = dataset_root / str(task_section["dataset"]["train_file"])
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

    dataset_meta = load_yaml(resolve_project_path(task_section["dataset"]["config"]))
    scaling_rule = dict(dataset_meta["scaling_rule"])
    field_scale_exponent = float(scaling_rule.get("field_scale_exponent", 0.0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_task(task_section, train_path).to(device)
    if not hasattr(model, "forward_canonical"):
        raise ValueError("Model does not implement forward_canonical(), cannot verify intrinsic STI.")

    checkpoint_state = load_checkpoint_state(checkpoint_path, device)
    model.load_state_dict(checkpoint_state["model_state_dict"])
    model.eval()

    per_key: dict[tuple[int, int], dict[float, dict[str, np.ndarray]]] = {}
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            y_star, characteristic_scale = model.forward_canonical(
                batch["x"],
                delta_t=batch["delta_t"],
                consts=batch["consts"],
            )
            y_pred = model(batch["x"], delta_t=batch["delta_t"], consts=batch["consts"])

            y_star_np = y_star.detach().cpu().numpy()
            char_scale_np = characteristic_scale.detach().cpu().numpy()
            y_pred_np = y_pred.detach().cpu().numpy()
            y_true_np = batch["y"].detach().cpu().numpy()
            view_scale_np = batch["view_scale"].detach().cpu().numpy().reshape(-1)
            local_np = batch["local_index"].detach().cpu().numpy()
            anchor_np = batch["anchor_index"].detach().cpu().numpy()
            delta_t_np = batch["delta_t"].detach().cpu().numpy()

            for idx in range(y_star_np.shape[0]):
                key = (int(local_np[idx]), int(anchor_np[idx]))
                per_key.setdefault(key, {})[float(view_scale_np[idx])] = {
                    "y_star": y_star_np[idx],
                    "char_scale": char_scale_np[idx],
                    "y_pred": y_pred_np[idx],
                    "y_true": y_true_np[idx],
                    "delta_t": delta_t_np[idx],
                }

    base_scale = 1.0
    per_scale: dict[str, dict[str, float]] = {}
    for scale in augment_scales:
        canonical_rel = []
        canonical_target_rel = []
        physical_rel = []
        physical_target_rel = []
        char_scale_rel = []

        for key, views in per_key.items():
            if base_scale not in views or float(scale) not in views:
                continue
            base_view = views[base_scale]
            scaled_view = views[float(scale)]

            canonical_rel.append(rel_l2(scaled_view["y_star"], base_view["y_star"]))
            canonical_target_rel.append(rel_l2(scaled_view["y_star"], base_view["y_true"]))

            inverse_factor = float(scale) ** (-field_scale_exponent)
            recovered_pred = inverse_factor * scaled_view["y_pred"]
            physical_rel.append(rel_l2(recovered_pred, base_view["y_pred"]))
            physical_target_rel.append(rel_l2(recovered_pred, base_view["y_true"]))

            base_char = np.asarray(base_view["char_scale"]).reshape(-1)
            scaled_char = np.asarray(scaled_view["char_scale"]).reshape(-1)
            char_scale_rel.append(rel_l2(scaled_char, base_char))

        if canonical_rel:
            per_scale[str(scale)] = {
                "mean_rel_l2_canonical_prediction_to_base_canonical_prediction": float(np.mean(canonical_rel)),
                "max_rel_l2_canonical_prediction_to_base_canonical_prediction": float(np.max(canonical_rel)),
                "mean_rel_l2_canonical_prediction_to_base_target": float(np.mean(canonical_target_rel)),
                "max_rel_l2_canonical_prediction_to_base_target": float(np.max(canonical_target_rel)),
                "mean_rel_l2_recovered_prediction_to_base_prediction": float(np.mean(physical_rel)),
                "max_rel_l2_recovered_prediction_to_base_prediction": float(np.max(physical_rel)),
                "mean_rel_l2_recovered_prediction_to_base_target": float(np.mean(physical_target_rel)),
                "max_rel_l2_recovered_prediction_to_base_target": float(np.max(physical_target_rel)),
                "mean_rel_l2_characteristic_scale_to_base_characteristic_scale": float(np.mean(char_scale_rel)),
                "max_rel_l2_characteristic_scale_to_base_characteristic_scale": float(np.max(char_scale_rel)),
            }

    return {
        "task": task_section["name"],
        "model_kind": model_section["kind"],
        "model_name": model_section["name"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint_state.get("epoch", -1)),
        "augment_scales": [float(x) for x in augment_scales],
        "field_scale_exponent": field_scale_exponent,
        "rule": (
            "Apply similarity augmentation on the test dataset on the fly; compare DimTime canonical predictions "
            "y* across views of the same sample, and compare inverse-scaled physical predictions against the base view."
        ),
        "per_scale": per_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--augment-scales", type=float, nargs="+", default=[1.0, 0.5, 2.0, 4.0])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    report = evaluate_dimtime_intrinsic_sti(
        resolve_project_path(args.config),
        resolve_project_path(args.checkpoint),
        augment_scales=[float(x) for x in args.augment_scales],
        batch_size=int(args.batch_size),
    )
    write_yaml(args.output, report)


if __name__ == "__main__":
    main()
