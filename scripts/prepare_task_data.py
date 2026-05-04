from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils import ensure_project_imports, load_yaml, resolve_project_path

ensure_project_imports()

from scripts.build_source_dataset import export_dataset as export_source_dataset
from scripts.build_augmented_dataset import export_dataset as export_augmented_dataset
from scripts.build_time_dataset import (
    export_dataset as export_time_dataset,
    export_ns_contextual_dataset_from_config,
)


def _is_single_scale_task(source_cfg: dict) -> bool:
    scales = [float(x) for x in source_cfg["dataset"]["scale_values"]]
    return len(scales) == 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    source = dict(cfg["source"])
    outputs = dict(cfg["outputs"])
    window = dict(cfg["window"])
    augment = dict(cfg["augment"])

    horizons = [int(x) for x in window["horizons"]]
    anchor_stride = int(window.get("anchor_stride", 1))
    augment_scales = [float(x) for x in augment["scales"]]
    materialize_augment = bool(augment.get("materialize", False))
    source_config = source.get("config")

    if source_config:
        source_cfg = load_yaml(resolve_project_path(source_config))
        base_scale = float(source_cfg["scaling_rule"]["base_scale"])
        scale1_root = resolve_project_path(source["scale1_root"])
        full_eval_root = resolve_project_path(source["full_eval_root"])
        window_scale1_root = resolve_project_path(outputs["window_scale1_root"])
        window_full_eval_root = resolve_project_path(outputs["window_full_eval_root"])
        single_scale = _is_single_scale_task(source_cfg)
        raw_kind = str(source_cfg["raw_data"]["kind"])

        if raw_kind == "fourierflow_ns_contextual":
            export_ns_contextual_dataset_from_config(
                resolve_project_path(source_config),
                window_scale1_root,
                horizons,
                anchor_stride,
            )
            return

        export_source_dataset(
            resolve_project_path(source_config),
            scale1_root,
            selected_scales=[base_scale],
        )
        if not single_scale:
            export_source_dataset(
                resolve_project_path(source_config),
                full_eval_root,
            )

        export_time_dataset(
            scale1_root,
            window_scale1_root,
            horizons,
            anchor_stride,
        )
        if single_scale:
            if window_full_eval_root != window_scale1_root:
                export_time_dataset(
                    scale1_root,
                    window_full_eval_root,
                    horizons,
                    anchor_stride,
                )
        else:
            export_time_dataset(
                full_eval_root,
                window_full_eval_root,
                horizons,
                anchor_stride,
            )

    if materialize_augment:
        export_augmented_dataset(
            resolve_project_path(outputs["window_scale1_root"]),
            resolve_project_path(outputs["augmented_root"]),
            augment_scales,
        )


if __name__ == "__main__":
    main()
