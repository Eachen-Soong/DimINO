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

from train import build_dataset, build_model_from_task, collate_batch, run_model


def inverse_output_scale(scale: float, field_scale_exponent: float) -> float:
    return float(scale) ** (-float(field_scale_exponent))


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


def evaluate_checkpoint(task_config_path: Path, checkpoint_path: Path) -> dict[str, Any]:
    task_cfg = load_yaml(task_config_path)
    task_section = dict(task_cfg["task"])
    dataset_cfg = dict(task_section["dataset"])
    model_section = dict(task_section["model"])

    dataset_root = resolve_project_path(dataset_cfg["root"])
    test_path = dataset_root / str(dataset_cfg["test_file"])
    data_task_cfg = load_yaml(dataset_root / "task_config.yaml")
    scaling_rule = dict(data_task_cfg["scaling_rule"])
    scale_values = [float(x) for x in data_task_cfg["dataset"]["scale_values"]]
    base_scale = float(scaling_rule["base_scale"])
    field_scale_exponent = float(scaling_rule.get("field_scale_exponent", 0.0))

    test_set = build_dataset(test_path, task_cfg=task_section)
    loader = DataLoader(test_set, batch_size=256, shuffle=False, collate_fn=collate_batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_task(task_section, dataset_root / str(dataset_cfg["train_file"])).to(device)
    checkpoint_state = load_checkpoint_state(checkpoint_path, device)
    model.load_state_dict(checkpoint_state["model_state_dict"])
    model.eval()

    preds = []
    targets = []
    scales = []
    local_indices = []
    anchor_indices = []
    horizon_indices = []
    delta_t = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            pred = run_model(model, batch, str(model_section["kind"]))
            preds.append(pred.detach().cpu().numpy())
            targets.append(batch["y"].detach().cpu().numpy())
            scales.append(batch["consts"][:, 0].detach().cpu().numpy())
            local_indices.append(batch["local_index"].detach().cpu().numpy())
            anchor_indices.append(batch["anchor_index"].detach().cpu().numpy())
            if "horizon_index" in batch:
                horizon_indices.append(batch["horizon_index"].detach().cpu().numpy())
            delta_t.append(batch["delta_t"].detach().cpu().numpy())

    pred_np = np.concatenate(preds, axis=0)
    target_np = np.concatenate(targets, axis=0)
    scale_np = np.concatenate(scales, axis=0)
    local_np = np.concatenate(local_indices, axis=0)
    anchor_np = np.concatenate(anchor_indices, axis=0)
    horizon_np = np.concatenate(horizon_indices, axis=0) if horizon_indices else None
    delta_t_np = np.concatenate(delta_t, axis=0)

    base_prediction_by_key: dict[tuple[int, ...], np.ndarray] = {}
    base_target_by_key: dict[tuple[int, ...], np.ndarray] = {}
    def sample_key(index: int) -> tuple[int, ...]:
        if horizon_np is None:
            return (int(local_np[index]), int(anchor_np[index]))
        return (int(local_np[index]), int(anchor_np[index]), int(horizon_np[index]))

    for idx in range(pred_np.shape[0]):
        if abs(float(scale_np[idx]) - base_scale) < 1.0e-8:
            key = sample_key(idx)
            base_prediction_by_key[key] = pred_np[idx]
            base_target_by_key[key] = target_np[idx]

    per_scale: dict[str, dict[str, float]] = {}
    for scale in scale_values:
        pred_to_pred = []
        pred_to_target = []
        direct_pred_to_scaled_target = []
        inverse_factor = inverse_output_scale(scale, field_scale_exponent)
        for idx in range(pred_np.shape[0]):
            if abs(float(scale_np[idx]) - scale) >= 1.0e-8:
                continue
            key = sample_key(idx)
            if key not in base_prediction_by_key:
                continue
            recovered_pred = inverse_factor * pred_np[idx]
            pred_to_pred.append(rel_l2(recovered_pred, base_prediction_by_key[key]))
            pred_to_target.append(rel_l2(recovered_pred, base_target_by_key[key]))
            direct_pred_to_scaled_target.append(rel_l2(pred_np[idx], target_np[idx]))
        if pred_to_pred:
            mask = np.isclose(scale_np, scale)
            per_scale[str(scale)] = {
                "inverse_output_scale_factor": inverse_factor,
                "mean_query_time": float(np.mean(delta_t_np[mask])),
                "mean_rel_l2_to_base_prediction": float(np.mean(pred_to_pred)),
                "max_rel_l2_to_base_prediction": float(np.max(pred_to_pred)),
                "mean_rel_l2_to_base_target": float(np.mean(pred_to_target)),
                "max_rel_l2_to_base_target": float(np.max(pred_to_target)),
                "mean_rel_l2_to_scaled_target": float(np.mean(direct_pred_to_scaled_target)),
                "max_rel_l2_to_scaled_target": float(np.max(direct_pred_to_scaled_target)),
            }

    return {
        "task": task_section["name"],
        "model_kind": model_section["kind"],
        "model_name": model_section["name"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint_state.get("epoch", -1)),
        "base_scale": base_scale,
        "field_scale_exponent": field_scale_exponent,
        "rule": "inverse-scale predictions at scale p and compare against base-scale predictions/targets for the same local trajectory, anchor, and queried horizon",
        "per_scale": per_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = evaluate_checkpoint(resolve_project_path(args.config), resolve_project_path(args.checkpoint))
    write_yaml(args.output, report)


if __name__ == "__main__":
    main()
